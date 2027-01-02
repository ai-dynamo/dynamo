// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use axum::body::Body;
use dynamo_model_card::local_model::runtime_config::{
    SGLANG_GENERATE_CAPABILITY, VLLM_INFERENCE_V1_GENERATE_CAPABILITY,
};
use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::Arc;
use tempfile::NamedTempFile;
use tokio_util::sync::CancellationToken;

#[test]
fn bounded_systemone_limit_accepts_operator_increases_and_warns_when_clamped() {
    let _keep = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    for (configured, effective, warned) in [
        ("128", 128, false),
        ("1024", 1024, false),
        ("8192", 4096, true),
    ] {
        let mut capture = tempfile::tempfile().unwrap();
        let subscriber = tracing_subscriber::fmt()
            .without_time()
            .with_ansi(false)
            .with_max_level(tracing::Level::WARN)
            .with_writer(capture.try_clone().unwrap())
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            temp_env::with_var("DYN_TEST_DECISION_LIMIT", Some(configured), || {
                assert_eq!(
                    bounded_systemone_limit("DYN_TEST_DECISION_LIMIT", 256, 4096),
                    effective
                );
            });
        });
        capture.seek(SeekFrom::Start(0)).unwrap();
        let mut logs = String::new();
        capture.read_to_string(&mut logs).unwrap();
        assert_eq!(
            logs.contains("lowering configured System One limit"),
            warned
        );
        assert_eq!(
            logs.contains("raising System One resource limit above the default"),
            configured == "1024"
        );
        if warned {
            assert!(logs.contains("requested=8192"), "{logs}");
            assert!(logs.contains("effective=4096"), "{logs}");
        }
    }
}

#[test]
fn bounded_systemone_limits_reject_invalid_values_and_preserve_defaults() {
    for configured in [
        None,
        Some("0"),
        Some("-1"),
        Some("abc"),
        Some("184467440737095516160"),
    ] {
        temp_env::with_var("DYN_TEST_DECISION_LIMIT", configured, || {
            assert_eq!(
                bounded_systemone_limit("DYN_TEST_DECISION_LIMIT", 256, 4096),
                256
            );
        });
    }
}

#[tokio::test]
async fn raised_systemone_limits_reach_state_and_admission() {
    temp_env::with_vars(
        [
            (env_llm::DYN_SYSTEMONE_MAX_INFLIGHT_BRANCHES, Some("512")),
            (env_llm::DYN_SYSTEMONE_MAX_INPUT_TOKENS, Some("131072")),
            (env_llm::DYN_SYSTEMONE_REQUEST_TIMEOUT_SECS, Some("600")),
        ],
        || {
            let service = HttpService::builder().build().unwrap();
            let state = service.state_clone();
            assert_eq!(state.systemone_max_inflight_branches(), 512);
            assert_eq!(state.systemone_max_input_tokens(), 131_072);
            assert_eq!(state.systemone_request_timeout(), Duration::from_secs(600));
            assert!(
                state
                    .systemone_admission()
                    .try_acquire_many_owned(512)
                    .is_ok()
            );
        },
    );
}

struct MtlsTestCertificates {
    ca: NamedTempFile,
    server_cert: NamedTempFile,
    server_key: NamedTempFile,
    client_identity_pem: Vec<u8>,
}

fn write_pem(contents: &str) -> NamedTempFile {
    let mut file = NamedTempFile::new().unwrap();
    file.write_all(contents.as_bytes()).unwrap();
    file
}

fn make_mtls_test_certificates() -> MtlsTestCertificates {
    let ca_key = rcgen::KeyPair::generate().unwrap();
    let mut ca_params = rcgen::CertificateParams::new(Vec::new()).unwrap();
    ca_params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
    let ca_cert = ca_params.self_signed(&ca_key).unwrap();

    let server_key = rcgen::KeyPair::generate().unwrap();
    let mut server_params = rcgen::CertificateParams::new(vec!["127.0.0.1".to_string()]).unwrap();
    server_params
        .extended_key_usages
        .push(rcgen::ExtendedKeyUsagePurpose::ServerAuth);
    let server_cert = server_params
        .signed_by(&server_key, &ca_cert, &ca_key)
        .unwrap();

    let client_key = rcgen::KeyPair::generate().unwrap();
    let mut client_params =
        rcgen::CertificateParams::new(vec!["dynamo-client".to_string()]).unwrap();
    client_params
        .extended_key_usages
        .push(rcgen::ExtendedKeyUsagePurpose::ClientAuth);
    let client_cert = client_params
        .signed_by(&client_key, &ca_cert, &ca_key)
        .unwrap();
    let client_identity_pem =
        format!("{}{}", client_cert.pem(), client_key.serialize_pem()).into_bytes();

    MtlsTestCertificates {
        ca: write_pem(&ca_cert.pem()),
        server_cert: write_pem(&server_cert.pem()),
        server_key: write_pem(&server_key.serialize_pem()),
        client_identity_pem,
    }
}

async fn wait_for_service_stage(state: &State, expected: ServiceStage) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(1);
    loop {
        if state.service_stage() == expected {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "service did not enter {expected} before timeout; current stage is {}",
            state.service_stage()
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[tokio::test]
async fn zstd_wire_limit_checks_declared_and_streamed_bytes() {
    use tower::ServiceExt;

    let json = b"{}";
    let encoded = bytes::Bytes::from(zstd::stream::encode_all(json.as_slice(), 0).unwrap());
    let limit = encoded.len() - 1;
    let router = axum::Router::new()
        .route(
            "/",
            axum::routing::post(|headers: axum::http::HeaderMap, body: Body| async move {
                super::super::openai::read_json_request_body(&headers, body).await
            }),
        )
        .layer(RequestDecompressionLayer::new().pass_through_unaccepted(true))
        .layer(axum::middleware::from_fn_with_state(
            Arc::new(ZstdLimitState {
                limit,
                mounted_protocols: Default::default(),
            }),
            limit_zstd_request_body,
        ));

    for known_length in [true, false] {
        let request = axum::extract::Request::post("/")
            .header(header::CONTENT_TYPE, "application/json")
            .header(header::CONTENT_ENCODING, "Zstd");
        let request = if known_length {
            request.header(header::CONTENT_LENGTH, encoded.len())
        } else {
            request
        };
        let chunks = futures::stream::iter([
            Ok::<_, std::convert::Infallible>(encoded.slice(..limit)),
            Ok(encoded.slice(limit..)),
        ]);
        let response = router
            .clone()
            .oneshot(request.body(Body::from_stream(chunks)).unwrap())
            .await
            .unwrap();
        assert_eq!(
            response.status(),
            StatusCode::PAYLOAD_TOO_LARGE,
            "known length: {known_length}"
        );
        assert_eq!(response.headers()[header::CONTENT_TYPE], "application/json");
        let body = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        let error: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(error["code"], 413);
        assert!(
            error["message"]
                .as_str()
                .unwrap()
                .contains(env_llm::DYN_HTTP_BODY_LIMIT_MB),
            "{error}"
        );
    }

    // A read error under the limit reaches the route after the received prefix.
    let chunks = futures::stream::iter([
        Ok(encoded.slice(..1)),
        Err(std::io::Error::other("client disconnected")),
    ]);
    let request = axum::extract::Request::post("/")
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::CONTENT_ENCODING, "zstd")
        .body(Body::from_stream(chunks))
        .unwrap();
    assert_eq!(
        router.clone().oneshot(request).await.unwrap().status(),
        StatusCode::BAD_REQUEST
    );

    let plain = vec![b' '; encoded.len()];
    let request = axum::extract::Request::post("/")
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::CONTENT_LENGTH, plain.len())
        .body(Body::from(plain))
        .unwrap();
    assert_eq!(
        router.oneshot(request).await.unwrap().status(),
        StatusCode::OK
    );
}

#[rstest::rstest]
#[case(false)]
#[case(true)]
#[tokio::test]
async fn test_http_tls_negotiation_and_client_authentication(#[case] mtls: bool) {
    let certificates = make_mtls_test_certificates();
    let untrusted_certificates = make_mtls_test_certificates();

    let service = HttpService::builder()
        .host("127.0.0.1")
        .port(0)
        .enable_tls(true)
        .tls_cert_path(Some(certificates.server_cert.path().to_path_buf()))
        .tls_key_path(Some(certificates.server_key.path().to_path_buf()))
        .tls_client_ca_cert_path(mtls.then(|| certificates.ca.path().to_path_buf()))
        .build()
        .unwrap();
    let cancel = CancellationToken::new();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = service.spawn_with_listener(cancel.clone(), listener).await;

    let root =
        reqwest::Certificate::from_pem(&std::fs::read(certificates.ca.path()).unwrap()).unwrap();
    let unauthenticated_client = reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .add_root_certificate(root.clone())
        .build()
        .unwrap();
    let authenticated_client = reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .add_root_certificate(root.clone())
        .identity(reqwest::Identity::from_pem(&certificates.client_identity_pem).unwrap())
        .build()
        .unwrap();
    let untrusted_client = reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .add_root_certificate(root)
        .identity(reqwest::Identity::from_pem(&untrusted_certificates.client_identity_pem).unwrap())
        .build()
        .unwrap();
    let url = format!("https://{addr}/live");
    let client = if mtls {
        &authenticated_client
    } else {
        &unauthenticated_client
    };
    let response = client.get(&url).send().await.unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::OK);
    assert_eq!(response.version(), reqwest::Version::HTTP_2);

    let http1_client = reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .add_root_certificate(
            reqwest::Certificate::from_pem(&std::fs::read(certificates.ca.path()).unwrap())
                .unwrap(),
        )
        .identity(reqwest::Identity::from_pem(&certificates.client_identity_pem).unwrap())
        .http1_only()
        .build()
        .unwrap();
    let response = http1_client.get(&url).send().await.unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::OK);
    assert_eq!(response.version(), reqwest::Version::HTTP_11);

    if mtls {
        let error = unauthenticated_client
            .get(&url)
            .send()
            .await
            .expect_err("client without a certificate must be rejected");
        assert!(!error.is_timeout(), "request timed out: {error}");
        let error = untrusted_client
            .get(&url)
            .send()
            .await
            .expect_err("client with an untrusted certificate must be rejected");
        assert!(!error.is_timeout(), "request timed out: {error}");
    }

    cancel.cancel();
    tokio::time::timeout(Duration::from_secs(2), handle)
        .await
        .expect("mTLS service did not stop")
        .unwrap()
        .unwrap();
}

#[tokio::test]
async fn test_http_mtls_requires_tls() {
    let service = HttpService::builder()
        .tls_client_ca_cert_path(Some(PathBuf::from("client-ca.crt")))
        .build()
        .unwrap();

    let error = service
        .run(CancellationToken::new())
        .await
        .expect_err("client CA without TLS must be rejected");
    assert_eq!(
        error.to_string(),
        "TLS must be enabled when a client CA certificate is configured"
    );
}

struct RuntimeLoraPreflightEngine {
    started: Arc<tokio::sync::Semaphore>,
    release: Arc<tokio::sync::Semaphore>,
    fail: bool,
}

#[test]
fn runtime_lora_warns_only_for_an_enabled_backend_inactivity_timeout() {
    let _interest_guard = crate::test_utils::tracing_interest_guard();
    for (enabled, configured, warned) in [
        (false, Some("30"), false),
        (true, None, false),
        (true, Some("0"), false),
        (true, Some("invalid"), false),
        (true, Some("30"), true),
    ] {
        let mut capture = tempfile::tempfile().unwrap();
        let subscriber = tracing_subscriber::fmt()
            .without_time()
            .with_ansi(false)
            .with_writer(capture.try_clone().unwrap())
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            temp_env::with_var(
                env_llm::DYN_HTTP_BACKEND_STREAM_TIMEOUT_SECS,
                configured,
                || {
                    let before = super::super::disconnect::backend_stream_timeout();
                    warn_runtime_lora_inactivity_timeout(enabled);
                    assert_eq!(super::super::disconnect::backend_stream_timeout(), before);
                },
            );
        });
        capture.seek(SeekFrom::Start(0)).unwrap();
        let mut logs = String::new();
        capture.read_to_string(&mut logs).unwrap();
        assert_eq!(
            logs.contains("silent runtime LoRA resolution/load gaps"),
            warned,
            "{logs}"
        );
        assert_eq!(
            logs.contains("quarantines the worker on expiry"),
            warned,
            "{logs}"
        );
        if warned {
            assert!(logs.contains("transport_inactivity_secs=30"), "{logs}");
            assert!(logs.contains("http_body_monitor_secs=60"), "{logs}");
        }
    }
}

#[async_trait::async_trait]
impl<Req, Resp>
    dynamo_runtime::engine::AsyncEngine<
        dynamo_runtime::pipeline::SingleIn<Req>,
        dynamo_runtime::pipeline::ManyOut<dynamo_runtime::protocols::annotated::Annotated<Resp>>,
        dynamo_runtime::pipeline::Error,
    > for RuntimeLoraPreflightEngine
where
    Req: Send + Sync + serde::Serialize + 'static,
    Resp: dynamo_runtime::engine::Data + serde::de::DeserializeOwned,
{
    async fn generate(
        &self,
        request: dynamo_runtime::pipeline::SingleIn<Req>,
    ) -> Result<
        dynamo_runtime::pipeline::ManyOut<dynamo_runtime::protocols::annotated::Annotated<Resp>>,
        dynamo_runtime::pipeline::Error,
    > {
        use dynamo_runtime::pipeline::AsyncEngineContextProvider;
        use dynamo_runtime::protocols::annotated::Annotated;

        let context = request.context();
        let release = self.release.clone();
        let request = serde_json::to_value(request.content()).unwrap();
        let (object, choice) = if request.get("messages").is_some() {
            (
                "chat.completion.chunk",
                serde_json::json!({
                    "index": 0, "delta": {"role":"assistant", "content":"ok"},
                    "finish_reason":"stop", "logprobs":null,
                }),
            )
        } else {
            (
                "text_completion",
                serde_json::json!({
                    "index":0, "text":"ok", "finish_reason":"stop", "logprobs":null,
                }),
            )
        };
        let data: Resp = serde_json::from_value(serde_json::json!({
            "id":"test-completion", "created":0, "object":object,
            "model":request["model"], "choices":[choice],
        }))
        .unwrap();
        let fail = self.fail;
        self.started.add_permits(1);
        let stream = async_stream::stream! {
            for _ in 0..17 {
                yield Annotated::from_annotation("event.dynamo.test.loading", &true).unwrap();
            }
            release.acquire().await.unwrap().forget();
            if fail {
                yield Annotated {
                    data: None, id: None, event: Some("error".into()), comment: None,
                    error: Some(dynamo_runtime::error::DynamoError::builder()
                        .class(dynamo_runtime::error::ErrorClass::InvalidRequest)
                        .reason(dynamo_runtime::error::ErrorReason::new("request.invalid_argument").unwrap())
                        .public_message("invalid_lora_adapter")
                        .diagnostic("private resolver source")
                        .build()),
                };
            } else {
                yield Annotated::from_data(data);
            }
        };
        Ok(dynamo_runtime::pipeline::ResponseStream::new(
            Box::pin(stream),
            context,
        ))
    }
}

#[tokio::test]
async fn runtime_lora_preflight_handles_annotation_prefixes_for_chat_and_completion_batches() {
    use dynamo_discovery::WorkerSet;
    use dynamo_model_card::{
        model_card::{LoraInfo, ModelDeploymentCard},
        model_type::{ModelInput, ModelType},
    };
    use dynamo_router_protocol::worker_type::WorkerType;

    tokio::time::timeout(Duration::from_secs(10), async {
        for check in [
            BackendErrorCheck::Skip,
            BackendErrorCheck::Bounded(Duration::ZERO),
        ] {
            let cancel = CancellationToken::new();
            let core = FrontendCore::new(FrontendCoreConfig {
                cancel_token: Some(cancel.clone()),
                ..Default::default()
            })
            .unwrap();
            let state = Arc::new(State::from_frontend(
                core.handle(),
                StateConfig {
                    model_readiness_policy: ModelReadinessPolicy::Http,
                    runtime_lora_config: RuntimeLoraConfig { enabled: true },
                    frontend_api_config: FrontendApiConfig::default(),
                    anthropic_api_enabled: false,
                    responses_api_enabled: false,
                    generate_capabilities: Vec::new(),
                    nvext_enabled: true,
                    sse_keep_alive: None,
                    streaming_backend_error_check: check,
                    migration_limit: 0,
                },
            ));
            state.flags.set(&EndpointType::Chat, true);
            state.flags.set(&EndpointType::Completion, true);
            let mut card = ModelDeploymentCard::default();
            card.model_input = ModelInput::Tokens;
            card.model_type = ModelType::Chat | ModelType::Completions;
            card.worker_type = Some(WorkerType::Aggregated);
            card.runtime_config
                .taints
                .insert("dynamo.runtime-lora/v2".into());
            for (key, value) in [
                ("supports_runtime_lora_resolution", serde_json::json!(true)),
                ("runtime_lora_protocol_versions", serde_json::json!([2])),
                ("runtime_lora_schemes", serde_json::json!(["custom"])),
            ] {
                card.runtime_config.set_engine_specific(key, value).unwrap();
            }
            let router = super::super::openai::chat_completions_router(state.clone(), None, None)
                .1
                .merge(super::super::openai::completions_router(state.clone(), None).1);
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let server_cancel = cancel.clone();
            let server = tokio::spawn(async move {
                axum::serve(listener, router)
                    .with_graceful_shutdown(server_cancel.cancelled_owned())
                    .await
                    .unwrap();
            });
            let client = reqwest::Client::builder()
                .no_proxy()
                .timeout(Duration::from_secs(5))
                .build()
                .unwrap();
            for (model, fail) in [
                ("base", false),
                ("base", true),
                ("preloaded", false),
                ("preloaded", true),
                ("base|custom:///adapter", false),
                ("base|custom:///adapter", true),
            ] {
                for (path, payload, prompts) in [
                    (
                        "/v1/chat/completions",
                        serde_json::json!({"messages":[{"role":"user","content":"hello"}]}),
                        1,
                    ),
                    ("/v1/completions", serde_json::json!({"prompt":"hello"}), 1),
                    (
                        "/v1/completions",
                        serde_json::json!({"prompt":["hello","world"]}),
                        2,
                    ),
                ] {
                    let engine = Arc::new(RuntimeLoraPreflightEngine {
                        started: Arc::new(tokio::sync::Semaphore::new(0)),
                        release: Arc::new(tokio::sync::Semaphore::new(0)),
                        fail,
                    });
                    let mut worker_card = card.clone();
                    let registered_model = if model == "preloaded" {
                        worker_card.lora = Some(LoraInfo {
                            name: "preloaded".into(),
                            max_gpu_lora_count: None,
                        });
                        "preloaded"
                    } else {
                        "base"
                    };
                    let mut workers =
                        WorkerSet::new("workers".into(), "checksum".into(), worker_card);
                    workers.set_chat_engine(engine.clone());
                    workers.set_completions_engine(engine.clone());
                    let (_instances, instance_rx) = tokio::sync::watch::channel(vec![1]);
                    let (_configs, config_rx) = tokio::sync::watch::channel(HashMap::from([(
                        1,
                        card.runtime_config.clone(),
                    )]));
                    workers.set_instance_watcher(instance_rx);
                    workers.set_test_runtime_config_watcher(config_rx);
                    assert!(
                        state
                            .manager()
                            .add_worker_set(registered_model, "workers", workers)
                    );
                    let mut body = payload;
                    body["model"] = model.into();
                    body["stream"] = true.into();
                    body["nvext"] = serde_json::json!({"annotations":["request_id"]});
                    if model == "base|custom:///adapter" {
                        for empty_workers in [false, true] {
                            _instances.send_replace(if empty_workers { vec![] } else { vec![1] });
                            _configs.send_replace(HashMap::new());
                            let unavailable = client
                                .post(format!("http://{address}{path}"))
                                .json(&body)
                                .send()
                                .await
                                .unwrap();
                            assert_eq!(
                                unavailable.status(),
                                reqwest::StatusCode::SERVICE_UNAVAILABLE
                            );
                            assert_eq!(
                                unavailable.json::<serde_json::Value>().await.unwrap()["message"],
                                "runtime_lora_capability_unavailable"
                            );
                            assert_eq!(engine.started.available_permits(), 0);
                        }
                        _instances.send_replace(vec![1]);
                        _configs.send_replace(HashMap::from([(1, card.runtime_config.clone())]));
                    }
                    let send = client
                        .post(format!("http://{address}{path}"))
                        .json(&body)
                        .send();
                    let response = tokio::spawn(send);
                    engine.started.acquire_many(prompts).await.unwrap().forget();
                    let runtime = model == "base|custom:///adapter";
                    let expected = if runtime && fail {
                        reqwest::StatusCode::BAD_REQUEST
                    } else {
                        reqwest::StatusCode::OK
                    };
                    let response = if runtime {
                        engine.release.add_permits(prompts as usize);
                        response.await.unwrap().unwrap()
                    } else {
                        let response = response.await.unwrap().unwrap();
                        engine.release.add_permits(prompts as usize);
                        response
                    };
                    assert_eq!(response.status(), expected, "{check:?} {model} {path}");
                    let body = response.text().await.unwrap();
                    if fail {
                        assert!(body.contains("invalid_lora_adapter"), "{body}");
                        assert!(!body.contains("custom:///"), "{body}");
                    } else {
                        let chunks: Vec<serde_json::Value> = body
                            .lines()
                            .filter_map(|line| line.strip_prefix("data: "))
                            .filter(|line| *line != "[DONE]")
                            .map(|line| serde_json::from_str(line).unwrap())
                            .collect();
                        assert!(!chunks.is_empty(), "{body}");
                        assert!(body.contains("[DONE]"), "{body}");
                        for chunk in chunks {
                            assert_eq!(chunk["model"], model, "{body}");
                            assert!(chunk.get("error").is_none(), "{body}");
                        }
                    }
                    assert!(!body.contains("private resolver source"), "{body}");
                }
            }
            cancel.cancel();
            server.await.unwrap();
        }
    })
    .await
    .expect("runtime LoRA HTTP preflight timed out");
}

struct ReadinessOnlyEngine;

#[async_trait::async_trait]
impl<Req, Resp>
    dynamo_runtime::engine::AsyncEngine<
        dynamo_runtime::pipeline::SingleIn<Req>,
        dynamo_runtime::pipeline::ManyOut<Resp>,
        dynamo_runtime::pipeline::Error,
    > for ReadinessOnlyEngine
where
    Req: Send + Sync + 'static,
    Resp: dynamo_runtime::engine::Data,
{
    async fn generate(
        &self,
        _request: dynamo_runtime::pipeline::SingleIn<Req>,
    ) -> Result<dynamo_runtime::pipeline::ManyOut<Resp>, dynamo_runtime::pipeline::Error> {
        unreachable!("model readiness must not dispatch inference")
    }
}

#[tokio::test]
async fn model_readiness_waits_for_topology_engine_and_routes() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let service = HttpService::builder().port(port).build().unwrap();
    let state = service.state_clone();
    let control = service.clone();
    let handle = tokio::spawn(async move {
        service
            .run_with_listener(CancellationToken::new(), listener)
            .await
            .unwrap();
    });
    let client = reqwest::Client::new();
    let base = format!("http://127.0.0.1:{port}");
    let model_name = "test/model";
    let ready_url = format!("{base}/v1/models/{model_name}/ready");
    let encoded_ready_url = format!("{base}/v1/models/test%2Fmodel/ready");
    assert_eq!(
        client.get(&ready_url).send().await.unwrap().status(),
        reqwest::StatusCode::NOT_FOUND
    );

    let mut card = dynamo_model_card::model_card::ModelDeploymentCard::default();
    card.worker_type = Some(dynamo_router_protocol::worker_type::WorkerType::Aggregated);
    card.needs = Vec::new();
    let mut workers =
        dynamo_discovery::WorkerSet::new("test-ns".to_string(), "worker".to_string(), card);
    let (members, receiver) = tokio::sync::watch::channel::<Vec<u64>>(vec![]);
    workers.set_instance_watcher(receiver);
    state
        .manager()
        .add_worker_set(model_name, "test-ns", workers);

    let response = client.get(&ready_url).send().await.unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::SERVICE_UNAVAILABLE);
    let body = response.json::<serde_json::Value>().await.unwrap();
    assert_eq!(body["ready"], false);
    assert_eq!(body["namespaces"]["test-ns"]["ready"], false);
    assert!(
        body["reason"]
            .as_str()
            .unwrap()
            .contains("required worker types")
    );
    members.send(vec![1]).unwrap();
    let response = client.get(&ready_url).send().await.unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::SERVICE_UNAVAILABLE);
    let body = response.json::<serde_json::Value>().await.unwrap();
    assert_eq!(body["namespaces"]["test-ns"]["ready"], true);
    assert_eq!(body["ready"], false);
    assert_eq!(body["reason"], "model has no usable serving engine");

    state
        .manager()
        .add_chat_completions_model(
            model_name,
            "worker",
            Arc::new(dynamo_discovery::engines::StreamingEngineAdapter::new(
                dynamo_discovery::engines::make_echo_engine(),
            )),
        )
        .unwrap();
    let response = client.get(&ready_url).send().await.unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        response.json::<serde_json::Value>().await.unwrap()["reason"],
        "model HTTP inference routes are not ready"
    );
    // Model readiness must not change process-level health or liveness.
    for path in ["/health", "/live"] {
        assert_eq!(
            client
                .get(format!("{base}{path}"))
                .send()
                .await
                .unwrap()
                .status(),
            reqwest::StatusCode::OK
        );
    }
    control
        .enable_model_endpoint(EndpointType::Chat, true)
        .unwrap();
    let response = client.get(&ready_url).send().await.unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::OK);
    let body = response.json::<serde_json::Value>().await.unwrap();
    assert_eq!(body["model"], model_name);
    assert_eq!(body["ready"], true);
    assert_eq!(body["reason"], serde_json::Value::Null);
    let response = client.get(&encoded_ready_url).send().await.unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::OK);
    let encoded_body = response.json::<serde_json::Value>().await.unwrap();
    assert_eq!(encoded_body["model"], model_name);
    assert_eq!(encoded_body["ready"], true);
    assert!(
        body["namespaces"]
            .as_object()
            .unwrap()
            .contains_key("test-ns")
    );
    assert_eq!(client.post(format!("{base}/v1/chat/completions")).json(&serde_json::json!({"model": model_name, "messages": [{"role": "user", "content": "test"}]})).send().await.unwrap().status(), reqwest::StatusCode::OK);
    control
        .enable_model_endpoint(EndpointType::Chat, false)
        .unwrap();
    assert_eq!(
        client.get(&ready_url).send().await.unwrap().status(),
        reqwest::StatusCode::SERVICE_UNAVAILABLE
    );
    state.manager().remove_model(model_name);
    assert_eq!(
        client.get(&ready_url).send().await.unwrap().status(),
        reqwest::StatusCode::NOT_FOUND
    );
    handle.abort();
}

#[tokio::test]
async fn model_readiness_rejects_tensor_only_without_blocking_other_models() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let service = HttpService::builder()
        .port(port)
        .enable_chat_endpoints(true)
        .enable_responses_endpoints(false)
        .enable_anthropic_endpoints(false)
        .build()
        .unwrap();
    let state = service.state_clone();
    let control = service.clone();
    state
        .manager()
        .add_tensor_model("tensor-only", "worker", Arc::new(ReadinessOnlyEngine))
        .unwrap();
    let mut card = dynamo_model_card::model_card::ModelDeploymentCard::default();
    card.worker_type = Some(dynamo_router_protocol::worker_type::WorkerType::Decode);
    card.needs = vec![vec![
        dynamo_router_protocol::worker_type::WorkerType::Prefill,
    ]];
    let mut incomplete = dynamo_discovery::WorkerSet::new("disagg".into(), "decode".into(), card);
    let chat_engine = Arc::new(dynamo_discovery::engines::StreamingEngineAdapter::new(
        dynamo_discovery::engines::make_echo_engine(),
    ));
    incomplete.set_chat_engine(chat_engine.clone());
    state
        .manager()
        .add_worker_set("tensor-only", "decode", incomplete);
    state
        .manager()
        .add_chat_completions_model("http-model", "worker", chat_engine)
        .unwrap();
    control
        .enable_model_endpoint(EndpointType::Chat, true)
        .unwrap();
    let handle = tokio::spawn(async move {
        service
            .run_with_listener(CancellationToken::new(), listener)
            .await
            .unwrap();
    });
    let client = reqwest::Client::new();
    let base = format!("http://127.0.0.1:{port}");
    let health_path = crate::frontend_input::health::configured_health_path();
    let require_model = format!("{health_path}?require_model=true");
    control
        .enable_model_endpoint(EndpointType::Chat, false)
        .unwrap();
    assert_eq!(
        get_status(port, &require_model).await,
        reqwest::StatusCode::SERVICE_UNAVAILABLE
    );
    control
        .enable_model_endpoint(EndpointType::Chat, true)
        .unwrap();
    assert_eq!(
        get_status(port, &require_model).await,
        reqwest::StatusCode::OK
    );

    let listing: serde_json::Value = client
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(listing["data"].as_array().unwrap().len(), 1);
    assert_eq!(listing["data"][0]["id"], "http-model");
    assert_eq!(
        client
            .get(format!("{base}/v1/models/tensor-only"))
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::SERVICE_UNAVAILABLE
    );

    let response = client
        .get(format!("{base}/v1/models/tensor-only/ready"))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::SERVICE_UNAVAILABLE);
    let body = response.json::<serde_json::Value>().await.unwrap();
    assert_eq!(body["ready"], false);
    assert!(
        body["namespaces"]
            .as_object()
            .unwrap()
            .values()
            .any(|ns| ns["ready"] == true)
    );
    assert_eq!(
        client
            .get(format!("{base}/v1/models/http-model/ready"))
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::OK
    );
    assert_eq!(
        client
            .get(format!("{base}/health"))
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::OK
    );
    state.start_draining();
    let response = client
        .get(format!("{base}/v1/models/http-model/ready"))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        response.json::<serde_json::Value>().await.unwrap()["reason"],
        "frontend is draining"
    );
    assert_eq!(
        client
            .get(format!("{base}/live"))
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::OK
    );
    handle.abort();
}

// These tests own route readiness, not either backend's wire format.
fn install_readiness_formats() {
    dynamo_generate_format::test_formats::install();
}

#[tokio::test]
async fn model_readiness_waits_for_generate_route_without_dispatching_inference() {
    install_readiness_formats();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let service = HttpService::builder()
        .port(port)
        .enable_engine_apis(true)
        .build()
        .unwrap();
    let state = service.state_clone();
    let control = service.clone();
    state
        .manager()
        .add_generate_model("generate-only", "worker", Arc::new(ReadinessOnlyEngine))
        .unwrap();
    control
        .enable_model_endpoint(EndpointType::Generate, false)
        .unwrap();
    let handle = tokio::spawn(async move {
        service
            .run_with_listener(CancellationToken::new(), listener)
            .await
            .unwrap();
    });
    let client = reqwest::Client::new();
    let url = format!("http://127.0.0.1:{port}/v1/models/generate-only/ready");
    let response = client.get(&url).send().await.unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        response.json::<serde_json::Value>().await.unwrap()["ready"],
        false
    );
    control
        .enable_model_endpoint(EndpointType::Generate, true)
        .unwrap();
    assert_eq!(
        client.get(&url).send().await.unwrap().status(),
        reqwest::StatusCode::OK
    );
    control
        .enable_model_endpoint(EndpointType::Generate, false)
        .unwrap();
    assert_eq!(
        client.get(&url).send().await.unwrap().status(),
        reqwest::StatusCode::SERVICE_UNAVAILABLE
    );
    handle.abort();
}

#[tokio::test]
async fn model_readiness_waits_for_transcriptions_route() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let service = HttpService::builder().port(port).build().unwrap();
    let state = service.state_clone();
    let control = service.clone();
    state
        .manager()
        .add_transcriptions_model("whisper", "worker", Arc::new(ReadinessOnlyEngine))
        .unwrap();
    control
        .enable_model_endpoint(EndpointType::Transcriptions, false)
        .unwrap();
    let handle = tokio::spawn(async move {
        service
            .run_with_listener(CancellationToken::new(), listener)
            .await
            .unwrap();
    });
    let client = reqwest::Client::new();
    let url = format!("http://127.0.0.1:{port}/v1/models/whisper/ready");
    assert_eq!(
        client.get(&url).send().await.unwrap().status(),
        reqwest::StatusCode::SERVICE_UNAVAILABLE
    );
    control
        .enable_model_endpoint(EndpointType::Transcriptions, true)
        .unwrap();
    assert_eq!(
        client.get(&url).send().await.unwrap().status(),
        reqwest::StatusCode::OK
    );
    handle.abort();
}

async fn spawn_derived_route_readiness_service(
    responses: bool,
    anthropic: bool,
) -> (HttpService, u16, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let service = HttpService::builder()
        .port(port)
        .enable_chat_endpoints(true)
        .enable_responses_endpoints(responses)
        .enable_anthropic_endpoints(anthropic)
        .build()
        .unwrap();
    service
        .model_manager()
        .add_chat_completions_model("derived-chat", "worker", Arc::new(ReadinessOnlyEngine))
        .unwrap();
    let running = service.clone();
    let handle = tokio::spawn(async move {
        running
            .run_with_listener(CancellationToken::new(), listener)
            .await
            .unwrap();
    });
    (service, port, handle)
}

async fn check_derived_route_readiness(endpoint: EndpointType) {
    for configured in [false, true] {
        let (responses, anthropic) = match endpoint {
            EndpointType::Responses => (configured, false),
            _ => (true, configured),
        };
        let (service, port, handle) =
            spawn_derived_route_readiness_service(responses, anthropic).await;
        let path = "/v1/models/derived-chat/ready";
        let health_path = crate::frontend_input::health::configured_health_path();
        let health = format!("{health_path}?require_model=true");
        let lifecycle_only = format!("{health_path}?require_model=false");

        assert_eq!(get_status(port, path).await, reqwest::StatusCode::OK);
        assert_eq!(get_status(port, &health).await, reqwest::StatusCode::OK);

        service.enable_model_endpoint(endpoint, false).unwrap();
        let expected = if configured {
            reqwest::StatusCode::SERVICE_UNAVAILABLE
        } else {
            reqwest::StatusCode::OK
        };
        assert!(service.model_endpoint_enabled(EndpointType::Chat));
        assert_eq!(get_status(port, path).await, expected);
        assert_eq!(get_status(port, &health).await, expected);
        assert_eq!(
            get_status(port, &lifecycle_only).await,
            reqwest::StatusCode::OK
        );

        service.enable_model_endpoint(endpoint, true).unwrap();
        assert_eq!(get_status(port, path).await, reqwest::StatusCode::OK);
        assert_eq!(get_status(port, &health).await, reqwest::StatusCode::OK);

        service.state().start_draining();
        assert_eq!(
            get_status(port, &health).await,
            reqwest::StatusCode::SERVICE_UNAVAILABLE
        );
        handle.abort();
    }
}

#[tokio::test]
async fn model_readiness_requires_configured_derived_routes() {
    for endpoint in [EndpointType::Responses, EndpointType::AnthropicMessages] {
        check_derived_route_readiness(endpoint).await;
    }
}

#[tokio::test]
async fn model_readiness_anthropic_preserves_exact_model_precedence() {
    let (service, port, handle) = spawn_derived_route_readiness_service(true, true).await;
    service
        .model_manager()
        .add_chat_completions_model(
            "derived-chat/ready",
            "worker",
            Arc::new(ReadinessOnlyEngine),
        )
        .unwrap();
    let client = reqwest::Client::new();
    let url = format!("http://127.0.0.1:{port}/v1/models/derived-chat/ready");
    let response = client
        .get(&url)
        .header("anthropic-version", "2023-06-01")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::OK);
    let body = response.json::<serde_json::Value>().await.unwrap();
    assert_eq!(body["id"], "derived-chat/ready");
    assert_eq!(body["type"], "model");
    assert!(body.get("ready").is_none());
    service
        .model_manager()
        .remove_chat_completions_model("derived-chat/ready")
        .unwrap();
    let response = client.get(&url).send().await.unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::OK);
    assert_eq!(
        response.json::<serde_json::Value>().await.unwrap()["ready"],
        true
    );
    service.state().start_draining();
    let response = client.get(&url).send().await.unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::SERVICE_UNAVAILABLE);
    let body = response.json::<serde_json::Value>().await.unwrap();
    assert_eq!(body["ready"], false);
    assert_eq!(body["reason"], "frontend is draining");
    handle.abort();
}

#[test]
fn batch_endpoint_enablement_is_fixed_at_build_time() {
    let disabled = HttpService::builder().build().unwrap();
    let error = disabled
        .enable_model_endpoint(EndpointType::Batch, true)
        .unwrap_err();
    assert_eq!(
        error.to_string(),
        "batch endpoint availability is fixed when the HTTP service is built"
    );
    assert!(!disabled.state.flags.get(&EndpointType::Batch));

    let enabled = HttpService::builder()
        .enable_batch_endpoints(true)
        .build()
        .unwrap();
    let error = enabled
        .enable_model_endpoint(EndpointType::Batch, false)
        .unwrap_err();
    assert_eq!(
        error.to_string(),
        "batch endpoint availability is fixed when the HTTP service is built"
    );
    assert!(enabled.state.flags.get(&EndpointType::Batch));
}

/// Actual HTTP docs must use the service flags and response-key configuration.
#[tokio::test]
async fn openapi_http_uses_service_configuration() {
    for enabled in [false, true] {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let service = HttpService::builder()
            .port(port)
            .enable_streaming_tool_dispatch(enabled)
            .enable_streaming_reasoning_dispatch(enabled)
            .reasoning_field(dynamo_model_card::reasoning_field::ReasoningField::Reasoning)
            .build()
            .unwrap();
        let cancel = CancellationToken::new();
        let server_cancel = cancel.clone();
        let server = tokio::spawn(async move {
            service
                .run_with_listener(server_cancel, listener)
                .await
                .unwrap()
        });
        let spec: serde_json::Value = reqwest::Client::builder()
            .no_proxy()
            .build()
            .unwrap()
            .get(format!("http://127.0.0.1:{port}/openapi.json"))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(spec["paths"]["/v1/chat/completions"]["post"]["responses"]["200"]["content"]["text/event-stream"]["itemSchema"]["anyOf"].as_array().unwrap().len(), if enabled { 3 } else { 1 });
        let properties = &spec["components"]["schemas"]["dynamo_protocols.chat.ChatCompletionResponseMessage"]
            ["properties"];
        assert!(properties.get("reasoning").is_some());
        assert!(properties.get("reasoning_content").is_none());
        cancel.cancel();
        server.await.unwrap();
    }
}

/// Handler metadata must not allow two registrations of the same method/path.
#[test]
fn openapi_metadata_does_not_change_duplicate_route_detection() {
    let mut docs = Vec::new();
    let mut seen = HashSet::new();
    let route = RouteDoc::new(axum::http::Method::POST, "/chat");
    append_route_docs(&mut docs, &mut seen, vec![route.clone()]).unwrap();
    assert!(
        append_route_docs(
            &mut docs,
            &mut seen,
            vec![route.with_openapi_kind(super::super::OpenApiRouteKind::ChatCompletions)]
        )
        .is_err()
    );
    assert_eq!(docs.len(), 1);
}

#[tokio::test]
#[serial_test::serial]
async fn test_health_endpoint_reflects_draining_before_cancellation() {
    temp_env::async_with_vars(
        [(env_llm::DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS, Some("1"))],
        async {
            let cancel_token = Arc::new(CancellationToken::new());
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("failed to bind ephemeral port");
            let port = listener.local_addr().unwrap().port();
            let service = HttpService::builder().port(port).build().unwrap();
            let state = service.state_clone();
            let inflight = state.acquire_inflight();

            let service_token = cancel_token.clone();
            let handle = tokio::spawn(async move {
                service
                    .run_with_listener((*service_token).clone(), listener)
                    .await
                    .unwrap();
            });

            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
            cancel_token.cancel();
            wait_for_service_stage(&state, ServiceStage::Draining).await;

            assert_eq!(state.service_stage(), ServiceStage::Draining);

            let client = reqwest::Client::new();
            let health = client
                .get(format!("http://localhost:{}/health", port))
                .send()
                .await
                .expect("health request failed");
            assert_eq!(health.status(), reqwest::StatusCode::SERVICE_UNAVAILABLE);

            let live = client
                .get(format!("http://localhost:{}/live", port))
                .send()
                .await
                .expect("live request failed");
            assert_eq!(live.status(), reqwest::StatusCode::OK);

            drop(inflight);
            handle.abort();
        },
    )
    .await;
}

#[tokio::test]
async fn test_health_lists_instances_only_on_request() {
    let (port, state, handle) = spawn_service(|builder| builder).await;
    state
        .discovery()
        .register(dynamo_runtime::discovery::DiscoverySpec::Endpoint {
            namespace: "ns".to_string(),
            component: "backend".to_string(),
            endpoint: "generate".to_string(),
            transport: dynamo_runtime::component::TransportType::Nats(
                "nats://localhost:4222".to_string(),
            ),
            device_type: None,
            request_plane_codec: None,
        })
        .await
        .unwrap();
    let client = reqwest::Client::new();

    let health: serde_json::Value = client
        .get(format!("http://localhost:{port}/health"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        health,
        serde_json::json!({"status": "healthy", "stage": "ready"})
    );

    let health: serde_json::Value = client
        .get(format!("http://localhost:{port}/health?instances=true"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health["status"], "healthy");
    assert_eq!(
        health["endpoints"],
        serde_json::json!(["dyn://ns.backend.generate"])
    );
    assert_eq!(health["instances"].as_array().unwrap().len(), 1);

    handle.abort();
}

#[tokio::test]
async fn test_service_observer_waits_for_inflight_requests() {
    let observer = Arc::new(ServiceObserver::default());
    let permit = observer.acquire_inflight();

    observer.start_draining();
    assert_eq!(observer.inflight_count(), 1);
    assert!(
        !observer
            .wait_inflight_zero_or_timeout(Duration::from_millis(1))
            .await
    );

    let waiter = {
        let observer = observer.clone();
        tokio::spawn(async move {
            observer
                .wait_inflight_zero_or_timeout(Duration::from_secs(1))
                .await
        })
    };
    tokio::task::yield_now().await;
    drop(permit);
    assert!(waiter.await.unwrap());
    assert_eq!(observer.inflight_count(), 0);
}

#[tokio::test]
async fn track_inflight_inference_preserves_length() {
    use axum::body::HttpBody;
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    let service = HttpService::builder().build().unwrap();
    let router = axum::Router::new()
        .route("/", axum::routing::get(|| async { Body::from("data") }))
        .layer(axum::middleware::from_fn_with_state(
            Arc::new(InferenceReadinessState {
                state: service.state_clone(),
                mounted_protocols: Default::default(),
            }),
            track_inflight_inference,
        ));

    let response = router
        .oneshot(axum::http::Request::new(Body::empty()))
        .await
        .unwrap();
    assert_eq!(response.status(), axum::http::StatusCode::OK);
    let body = response.into_body();
    assert_eq!(body.size_hint().exact(), Some(4));
    assert_eq!(body.collect().await.unwrap().to_bytes(), "data");
}

#[tokio::test]
async fn test_admin_routes_only_on_admin_listener() {
    // Off by default, and bound to loopback when enabled.
    assert!(HttpService::builder().build().unwrap().admin.is_none());
    let enabled = HttpService::builder()
        .enable_admin_api(true)
        .build()
        .unwrap();
    assert!(enabled.admin.as_ref().unwrap().addr.ip().is_loopback());

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let admin_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let admin_addr = admin_listener.local_addr().unwrap();
    let cancel = CancellationToken::new();
    let _shutdown = cancel.clone().drop_guard();
    let handle = tokio::spawn(async move {
        enabled
            .run_inner(cancel, Some(listener), Some(admin_listener))
            .await
    });

    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(10))
        .build()
        .unwrap();
    for (method, path) in [
        (reqwest::Method::GET, "/busy_threshold"),
        (reqwest::Method::POST, "/busy_threshold"),
        (reqwest::Method::GET, "/router_policy/busy_threshold"),
        (reqwest::Method::POST, "/router_policy/busy_threshold"),
        (reqwest::Method::GET, "/router_policy"),
        (reqwest::Method::PATCH, "/router_policy"),
    ] {
        let response = client
            .request(method, format!("http://{addr}{path}"))
            .json(&serde_json::json!({"model": "missing"}))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::NOT_FOUND, "{path}");
    }

    let admin = client
        .get(format!("http://{admin_addr}/busy_threshold"))
        .send()
        .await
        .expect("admin request failed");
    assert_eq!(admin.status(), reqwest::StatusCode::OK);
    handle.abort();
}

#[tokio::test]
async fn test_admin_port_bind_failure_aborts_startup() {
    let taken = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let taken_addr = taken.local_addr().unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let service = HttpService::builder()
        .enable_admin_api(true)
        .admin_host(taken_addr.ip().to_string())
        .admin_port(taken_addr.port())
        .build()
        .unwrap();
    let result = tokio::time::timeout(
        Duration::from_secs(10),
        service.run_with_listener(CancellationToken::new(), listener),
    )
    .await
    .expect("startup did not abort");
    let error = result.expect_err("occupied admin port must abort startup");
    assert!(error.to_string().contains("Failed to bind admin listener"));
}

/// Starts an `HttpService` on an ephemeral local port.
///
/// Applies `configure` before starting the service. These tests run before the
/// readiness check, so no model registration is required.
async fn spawn_service(
    configure: impl FnOnce(HttpServiceConfigBuilder) -> HttpServiceConfigBuilder,
) -> (u16, Arc<State>, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let service = configure(HttpService::builder().port(port))
        .build()
        .unwrap();
    let state = service.state_clone();
    let handle = tokio::spawn(async move {
        service
            .run_with_listener(CancellationToken::new(), listener)
            .await
            .ok();
    });

    // Allow the server to begin accepting connections.
    tokio::time::sleep(Duration::from_millis(20)).await;

    (port, state, handle)
}

async fn spawn_default_service() -> (u16, tokio::task::JoinHandle<()>) {
    let (port, _, handle) = spawn_service(|builder| builder).await;
    (port, handle)
}

#[tokio::test]
async fn test_batch_proxy_uses_frontend_without_inference_admission() {
    let mut gateway = mockito::Server::new_async().await;
    let list = gateway
        .mock("GET", "/v1/batches")
        .match_header("authorization", "Bearer batch-test")
        .with_status(200)
        .with_body(r#"{"object":"list","data":[]}"#)
        .create_async()
        .await;
    let (port, state, handle) =
        spawn_service(|builder| builder.batch_gateway_url(Some(gateway.url()))).await;
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(5))
        .build()
        .unwrap();
    // No model is registered: batch control-plane calls must still work.
    let response = client
        .get(format!("http://127.0.0.1:{port}/v1/batches"))
        .header("authorization", "Bearer batch-test")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::OK);
    assert_eq!(
        response.json::<serde_json::Value>().await.unwrap()["object"],
        "list"
    );
    assert_eq!(state.inflight_count(), 0);
    list.assert_async().await;
    handle.abort();
    let _ = handle.await;
}

#[tokio::test]
#[serial_test::serial]
async fn test_batch_upload_limit_preserves_online_json_limit() {
    temp_env::async_with_vars(
        [
            (env_llm::DYN_HTTP_BODY_LIMIT_MB, Some("1")),
            (env_llm::DYN_BATCH_UPLOAD_BODY_LIMIT_MB, Some("3")),
        ],
        async {
            let mut gateway = mockito::Server::new_async().await;
            let upload = gateway
                .mock("POST", "/v1/files")
                .with_status(200)
                .with_body(r#"{"id":"file-1"}"#)
                .create_async()
                .await;
            let (port, _, task) =
                spawn_service(|builder| builder.batch_gateway_url(Some(gateway.url()))).await;
            let task = tokio_util::task::AbortOnDropHandle::new(task);
            let client = reqwest::Client::builder()
                .no_proxy()
                .timeout(Duration::from_secs(5))
                .build()
                .unwrap();
            let body = serde_json::to_vec(&serde_json::json!({
                "model": "model", "input": "x".repeat(2 * 1024 * 1024),
            }))
            .unwrap();
            let response = client
                .post(format!("http://127.0.0.1:{port}/v1/files"))
                .body(body.clone())
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), reqwest::StatusCode::OK);
            let _ = response.bytes().await.unwrap();
            let response = client
                .post(format!("http://127.0.0.1:{port}/v1/responses"))
                .header("content-type", "application/json")
                .body(body)
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), reqwest::StatusCode::PAYLOAD_TOO_LARGE);
            assert_eq!(
                response.json::<serde_json::Value>().await.unwrap()["code"],
                413
            );
            upload.assert_async().await;
            task.abort();
            let _ = task.await;
        },
    )
    .await;
}

#[tokio::test]
#[serial_test::serial]
async fn test_shutdown_closes_stalled_batch_downloads() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    trait Connection: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send {}
    impl<T: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send> Connection for T {}

    temp_env::async_with_vars(
        [
            (env_llm::DYN_BATCH_MAX_FILE_TRANSFERS, Some("1")),
            (env_llm::DYN_HTTP_WRITE_IDLE_TIMEOUT_SECS, Some("120")),
            (env_llm::DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS, Some("1")),
        ],
        tokio::time::timeout(Duration::from_secs(20), async {
            for is_tls in [false, true] {
                let released = CancellationToken::new();
                let body_released = released.clone();
                let upstream_router = axum::Router::new().route(
                    "/v1/files/file-1/content",
                    axum::routing::get(move || {
                        let guard = body_released.clone().drop_guard();
                        async move {
                            let chunk = axum::body::Bytes::from(vec![b'x'; 65536]);
                            axum::body::Body::from_stream(async_stream::stream! {
                                let _guard = guard;
                                loop { yield Ok::<_, std::io::Error>(chunk.clone()); }
                            })
                        }
                    }),
                );
                let upstream_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let upstream_addr = upstream_listener.local_addr().unwrap();
                let upstream_cancel = CancellationToken::new();
                let _upstream_guard = upstream_cancel.clone().drop_guard();
                let upstream_task =
                    tokio_util::task::AbortOnDropHandle::new(tokio::spawn(async move {
                        axum::serve(upstream_listener, upstream_router)
                            .with_graceful_shutdown(upstream_cancel.cancelled_owned())
                            .await
                            .unwrap();
                    }));

                let certificates = make_mtls_test_certificates();
                let service = HttpService::builder()
                    .host("127.0.0.1")
                    .port(0)
                    .batch_gateway_url(Some(format!("http://{upstream_addr}")))
                    .enable_tls(is_tls)
                    .tls_cert_path(is_tls.then(|| certificates.server_cert.path().to_path_buf()))
                    .tls_key_path(is_tls.then(|| certificates.server_key.path().to_path_buf()))
                    .build()
                    .unwrap();
                let state = service.state_clone();
                let cancel = CancellationToken::new();
                let _guard = cancel.clone().drop_guard();
                let server_cancel = cancel.clone();
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let addr = listener.local_addr().unwrap();
                let mut task = tokio_util::task::AbortOnDropHandle::new(tokio::spawn(async move {
                    service.run_with_listener(server_cancel, listener).await
                }));
                let stream = tokio::net::TcpStream::connect(addr).await.unwrap();
                let mut client: Box<dyn Connection> = if is_tls {
                    let config = dynamo_runtime::tls_utils::client_tls_config(
                        Some(certificates.ca.path()),
                        false,
                        None,
                        None,
                    )
                    .unwrap();
                    let connector = tokio_rustls::TlsConnector::from(Arc::new(config));
                    Box::new(
                        connector
                            .connect(
                                rustls::pki_types::ServerName::try_from("127.0.0.1").unwrap(),
                                stream,
                            )
                            .await
                            .unwrap(),
                    )
                } else {
                    Box::new(stream)
                };
                client
                    .write_all(b"GET /v1/files/file-1/content HTTP/1.1\r\nHost: localhost\r\n\r\n")
                    .await
                    .unwrap();
                client.flush().await.unwrap();
                let mut headers = Vec::new();
                while !headers.ends_with(b"\r\n\r\n") {
                    assert!(headers.len() < 8192);
                    headers.push(client.read_u8().await.unwrap());
                }
                assert!(headers.starts_with(b"HTTP/1.1 200"));
                assert_eq!(state.inflight_count(), 0);
                assert!(!released.is_cancelled());
                // The 120-second idle deadline cannot make the 1-second drain pass.
                cancel.cancel();
                tokio::time::timeout(Duration::from_secs(3), &mut task)
                    .await
                    .unwrap()
                    .unwrap()
                    .unwrap();
                assert_eq!(state.service_stage(), ServiceStage::Stopping);
                tokio::time::timeout(Duration::from_secs(1), released.cancelled())
                    .await
                    .expect("frontend retained upstream response");
                drop(client);
                upstream_task.abort();
                let _ = upstream_task.await;
            }
        }),
    )
    .await
    .unwrap();
}

#[tokio::test]
#[serial_test::serial]
async fn shutdown_deadline_interrupts_handlers_and_response_bodies() {
    temp_env::async_with_vars(
        [(env_llm::DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS, Some("1"))],
        async {
            for (tls, before_headers) in [(false, false), (true, true)] {
                    let certificates = make_mtls_test_certificates();
                    let parent = CancellationToken::new();
                    let mut service = HttpService::builder()
                        .host("127.0.0.1").port(0).enable_tls(tls)
                        .cancel_token(Some(parent.clone()))
                        .tls_cert_path(tls.then(|| certificates.server_cert.path().to_path_buf()))
                        .tls_key_path(tls.then(|| certificates.server_key.path().to_path_buf()))
                        .build().unwrap();
                    let state = service.state_clone();
                    let entered = CancellationToken::new();
                    let released = CancellationToken::new();
                    let handler_entered = entered.clone();
                    let handler_released = released.clone();
                    service.router = axum::Router::new().route("/blocked", axum::routing::get(move || {
                        let entered = handler_entered.clone();
                        let guard = handler_released.clone().drop_guard();
                        async move {
                            entered.cancel();
                            if before_headers { std::future::pending::<()>().await; }
                            Body::from_stream(async_stream::stream! {
                                let _guard = guard;
                                yield Ok::<_, std::io::Error>(axum::body::Bytes::from_static(b"first"));
                                std::future::pending::<()>().await;
                            })
                        }
                    })).layer(axum::middleware::from_fn_with_state(
                        Arc::new(InferenceReadinessState {
                            state: state.clone(),
                            mounted_protocols: Default::default(),
                        }),
                        track_inflight_inference,
                    ));
                    let cancel = CancellationToken::new();
                    let server_cancel = cancel.clone();
                    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                    let address = listener.local_addr().unwrap();
                    let task = tokio_util::task::AbortOnDropHandle::new(tokio::spawn(async move {
                        service.run_with_listener(server_cancel, listener).await
                    }));
                    let client = reqwest::Client::builder().no_proxy().danger_accept_invalid_certs(true)
                        .timeout(Duration::from_secs(4)).build().unwrap();
                    let request = client.get(format!("{}://{address}/blocked", if tls { "https" } else { "http" })).send();
                    let mut request = Some(tokio::spawn(request));
                    tokio::time::timeout(Duration::from_secs(2), entered.cancelled()).await.unwrap();
                    let response = if before_headers { None } else { Some(request.take().unwrap().await.unwrap().unwrap()) };
                    cancel.cancel();
                    if let Some(response) = response {
                        assert!(response.bytes().await.is_err(), "interruption must not look like EOF");
                    }
                    tokio::time::timeout(Duration::from_secs(3), task).await.unwrap().unwrap().unwrap();
                    tokio::time::timeout(Duration::from_secs(1), released.cancelled()).await.unwrap();
                    if let Some(request) = request
                        && let Ok(response) = request.await.unwrap()
                    {
                        assert_eq!(response.status(), reqwest::StatusCode::SERVICE_UNAVAILABLE);
                    }
                    assert_eq!(state.inflight_count(), 0);
                    assert!(!parent.is_cancelled(), "local deadline must not cancel the runtime");
            }
        },
    ).await;
}

/// Verifies that an unsupported content type returns the standard JSON error
/// envelope instead of Axum's default plain-text rejection.
#[tokio::test]
async fn test_responses_non_json_content_type_returns_json_error() {
    let (port, handle) = spawn_default_service().await;

    let resp = reqwest::Client::new()
        .post(format!("http://localhost:{port}/v1/responses"))
        .header("content-type", "text/plain")
        .body(r#"{"model":"model","input":"hi"}"#)
        .send()
        .await
        .expect("request failed");

    assert_eq!(resp.status(), reqwest::StatusCode::UNSUPPORTED_MEDIA_TYPE);
    let body: serde_json::Value = resp.json().await.expect("body must be JSON");
    assert_eq!(body["code"], 415);
    assert_eq!(
        body["message"],
        "Expected request with Content-Type application/json"
    );

    handle.abort();
}

#[tokio::test]
async fn test_embeddings_non_json_content_type_returns_json_error() {
    let (port, handle) = spawn_default_service().await;

    let resp = reqwest::Client::new()
        .post(format!("http://localhost:{port}/v1/embeddings"))
        .header("content-type", "text/plain")
        .body(r#"{"model":"model","input":"hi"}"#)
        .send()
        .await
        .expect("request failed");

    assert_eq!(resp.status(), reqwest::StatusCode::UNSUPPORTED_MEDIA_TYPE);
    assert_eq!(
        resp.headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .map(|v| v.starts_with("application/json")),
        Some(true),
        "the 415 must be JSON, not Axum's text/plain rejection"
    );
    let body: serde_json::Value = resp.json().await.expect("body must be JSON");
    assert_eq!(body["code"], 415);
    assert_eq!(
        body["message"],
        "Expected request with Content-Type application/json"
    );

    handle.abort();
}

/// Verifies that malformed JSON returns the standard JSON error envelope
/// instead of Axum's default plain-text rejection.
#[tokio::test]
async fn test_responses_malformed_json_returns_json_error() {
    let (port, handle) = spawn_default_service().await;

    let resp = reqwest::Client::new()
        .post(format!("http://localhost:{port}/v1/responses"))
        .header("content-type", "application/json")
        .body(r#"{"model":"model","input":"#)
        .send()
        .await
        .expect("request failed");

    assert_eq!(resp.status(), reqwest::StatusCode::BAD_REQUEST);
    let body: serde_json::Value = resp.json().await.expect("body must be JSON");
    assert_eq!(body["code"], 400);
    assert!(
        body["message"]
            .as_str()
            .expect("message must be a string")
            .starts_with("Failed to deserialize the JSON body into the target type"),
        "unexpected message: {}",
        body["message"]
    );

    handle.abort();
}

/// Verifies that an unknown response ID returns a JSON `404 Not Found` response.
#[tokio::test]
async fn test_unknown_response_id_returns_json_404() {
    let (port, handle) = spawn_default_service().await;

    let resp = reqwest::Client::new()
        .get(format!("http://localhost:{port}/v1/responses/resp_missing"))
        .send()
        .await
        .expect("request failed");

    assert_eq!(resp.status(), reqwest::StatusCode::NOT_FOUND);
    let body: serde_json::Value = resp.json().await.expect("body must be JSON");
    assert_eq!(body["code"], 404);
    assert_eq!(
        body["message"],
        "Route not found: GET /v1/responses/resp_missing"
    );

    handle.abort();
}

/// Verifies that an oversized request body returns a JSON `413 Payload Too Large`
/// response.
#[tokio::test]
#[serial_test::serial]
async fn test_oversized_body_returns_json_413() {
    temp_env::async_with_vars([(env_llm::DYN_HTTP_BODY_LIMIT_MB, Some("1"))], async move {
        let (port, handle) = spawn_default_service().await;

        let oversized = serde_json::json!({
            "model": "model",
            "input": "x".repeat(2 * 1024 * 1024),
        });
        let resp = reqwest::Client::new()
            .post(format!("http://localhost:{port}/v1/responses"))
            .header("content-type", "application/json")
            .body(serde_json::to_vec(&oversized).unwrap())
            .send()
            .await
            .expect("request failed");

        assert_eq!(resp.status(), reqwest::StatusCode::PAYLOAD_TOO_LARGE);
        let body: serde_json::Value = resp.json().await.expect("body must be JSON");
        assert_eq!(body["code"], 413);
        assert_eq!(
            body["message"],
            format!(
                "Request body exceeds the limit of 1 MB set by {}",
                env_llm::DYN_HTTP_BODY_LIMIT_MB
            )
        );

        handle.abort();
    })
    .await;
}

/// Verifies that unmatched routes return `404 Not Found` while registered
/// inference routes return `503 Service Unavailable` during draining.
#[tokio::test]
async fn test_unmatched_route_while_draining_returns_json_404() {
    let (port, state, handle) = spawn_service(|builder| builder).await;
    state.start_draining();

    let client = reqwest::Client::new();
    let unmatched = client
        .get(format!("http://localhost:{port}/v1/not_a_route"))
        .send()
        .await
        .expect("request failed");

    assert_eq!(unmatched.status(), reqwest::StatusCode::NOT_FOUND);
    let body: serde_json::Value = unmatched.json().await.expect("body must be JSON");
    assert_eq!(body["code"], 404);

    let registered = client
        .post(format!("http://localhost:{port}/v1/responses"))
        .json(&serde_json::json!({"model": "model", "input": "hi"}))
        .send()
        .await
        .expect("request failed");

    assert_eq!(
        registered.status(),
        reqwest::StatusCode::SERVICE_UNAVAILABLE,
        "draining must still reject registered inference routes"
    );

    handle.abort();
}

/// Verifies that unmatched routes under the Anthropic Messages API path return
/// the Anthropic error envelope.
#[tokio::test]
// Serial because other tests set `DYN_HTTP_SVC_ANTHROPIC_PATH`.
#[serial_test::serial]
async fn test_unmatched_anthropic_route_returns_anthropic_envelope() {
    let (port, _state, handle) = spawn_service(|builder| builder).await;

    let resp = reqwest::Client::new()
        .get(format!("http://localhost:{port}/v1/messages/missing"))
        .header("anthropic-version", "2023-06-01")
        .send()
        .await
        .expect("request failed");

    assert_eq!(resp.status(), reqwest::StatusCode::NOT_FOUND);
    let body: serde_json::Value = resp.json().await.expect("body must be JSON");
    assert_eq!(body["type"], "error");
    assert_eq!(body["error"]["type"], "not_found_error");
    assert_eq!(
        body["error"]["message"],
        "Route not found: GET /v1/messages/missing"
    );

    let openai_response = reqwest::Client::new()
        .get(format!("http://localhost:{port}/v1/messages_beta/missing"))
        .send()
        .await
        .expect("request failed");

    assert_eq!(openai_response.status(), reqwest::StatusCode::NOT_FOUND);
    let openai_body: serde_json::Value = openai_response.json().await.expect("body must be JSON");
    assert_eq!(openai_body["code"], 404);
    assert_eq!(
        openai_body["message"],
        "Route not found: GET /v1/messages_beta/missing"
    );
    assert!(
        openai_body.get("error").is_none(),
        "sibling paths must use the OpenAI error envelope"
    );

    handle.abort();
}

#[tokio::test]
async fn test_disabled_endpoint_returns_json_404() {
    let (port, state, handle) = spawn_service(|builder| builder).await;
    state.flags.set(&EndpointType::Chat, false);

    let resp = reqwest::Client::new()
        .post(format!("http://localhost:{port}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": "model",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .expect("request failed");

    assert_eq!(resp.status(), reqwest::StatusCode::NOT_FOUND);
    let body: serde_json::Value = resp.json().await.expect("body must be JSON");
    assert_eq!(body["code"], 404);
    assert_eq!(body["type"], "Not Found");
    assert_eq!(
        body["message"],
        "The `/v1/chat/completions` endpoint is disabled on this frontend. \
         If no registered model serves it, \
         its workers may be stopped or still starting."
    );

    handle.abort();
}

#[tokio::test]
// Serial because other tests set `DYN_HTTP_SVC_ANTHROPIC_PATH`.
#[serial_test::serial]
async fn test_disabled_anthropic_endpoint_returns_anthropic_envelope() {
    let (port, state, handle) = spawn_service(|builder| builder).await;
    state.flags.set(&EndpointType::AnthropicMessages, false);

    let resp = reqwest::Client::new()
        .post(format!("http://localhost:{port}/v1/messages"))
        .header("anthropic-version", "2023-06-01")
        .json(&serde_json::json!({
            "model": "model",
            "max_tokens": 4,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .expect("request failed");

    assert_eq!(resp.status(), reqwest::StatusCode::NOT_FOUND);
    let request_id = resp
        .headers()
        .get("request-id")
        .expect("request-id header must be set")
        .to_str()
        .unwrap()
        .to_string();
    let body: serde_json::Value = resp.json().await.expect("body must be JSON");
    assert_eq!(body["error"]["type"], "not_found_error");
    let message = body["error"]["message"].as_str().unwrap();
    assert!(
        message.starts_with("The `/v1/messages` endpoint is disabled"),
        "{message}"
    );
    assert_eq!(body["request_id"], request_id);

    handle.abort();
}

#[tokio::test]
// Serial because other tests set the Generate path variables.
#[serial_test::serial]
async fn test_disabled_generate_endpoints_return_format_error_body() {
    install_readiness_formats();
    let (port, state, handle) = temp_env::async_with_vars(
        [
            (dynamo_generate_format::FORMAT_ENV, None::<&str>),
            (HTTP_SVC_VLLM_GENERATE_PATH_ENV, None),
            (HTTP_SVC_SGLANG_GENERATE_PATH_ENV, None),
        ],
        async { spawn_service(|builder| builder.enable_engine_apis(true)).await },
    )
    .await;
    state.flags.set(&EndpointType::Generate, false);

    let client = reqwest::Client::new();
    // Only the vLLM stand-in puts the status code into its `error_body`.
    for (path, code) in [("/generate", None), ("/inference/v1/generate", Some(404))] {
        let resp = client
            .post(format!("http://localhost:{port}{path}"))
            .json(&serde_json::json!({"text": "hi"}))
            .send()
            .await
            .expect("request failed");

        assert_eq!(resp.status(), reqwest::StatusCode::NOT_FOUND);
        let body: serde_json::Value = resp.json().await.expect("body must be JSON");
        let message = body["error"]["message"].as_str().unwrap();
        assert!(
            message.starts_with(&format!("The `{path}` endpoint is disabled")),
            "{message}"
        );
        assert_eq!(body["error"]["code"].as_u64(), code, "{body}");
    }

    handle.abort();
}

/// Verifies that Anthropic fallback routing matches complete path segments.
#[test]
fn test_path_within_namespace() {
    assert!(path_within_namespace("/v1/messages", "/v1/messages"));
    assert!(path_within_namespace("/v1/messages/", "/v1/messages"));
    assert!(path_within_namespace(
        "/v1/messages/missing",
        "/v1/messages"
    ));
    assert!(path_within_namespace(
        "/v1/messages/missing",
        "/v1/messages/"
    ));
    assert!(!path_within_namespace("/v1/messages_beta", "/v1/messages"));
    assert!(!path_within_namespace("/v1/messages-v2", "/v1/messages"));
    assert!(!path_within_namespace(
        "/v1/chat/completions",
        "/v1/messages"
    ));
}

/// Verifies that `GET /v1/responses` returns `405 Method Not Allowed` and an
/// `Allow: POST` header.
#[tokio::test]
async fn test_registered_route_with_unsupported_method_returns_405() {
    let (port, handle) = spawn_default_service().await;

    let resp = reqwest::Client::new()
        .get(format!("http://localhost:{port}/v1/responses"))
        .send()
        .await
        .expect("request failed");

    assert_eq!(resp.status(), reqwest::StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(
        resp.headers()
            .get(reqwest::header::ALLOW)
            .and_then(|value| value.to_str().ok()),
        Some("POST"),
        "expected Allow header to contain POST"
    );

    handle.abort();
}

fn make_chat_engine()
-> dynamo_discovery::types::openai::chat_completions::OpenAIChatCompletionsStreamingEngine {
    Arc::new(dynamo_discovery::engines::StreamingEngineAdapter::new(
        dynamo_discovery::engines::make_echo_engine(),
    ))
}

// Test extensions read live state via the narrowed context captured in the
// handler closure (the Python bridge's shape), not Router::with_state.
fn readiness_extension(context: FrontendExtensionContext) -> anyhow::Result<FrontendRouteSet> {
    Ok(FrontendRouteSet::builder()
        .get("/test/frontend-route", move || {
            let context = context.clone();
            async move {
                if context.has_any_ready_model() {
                    axum::http::StatusCode::OK
                } else {
                    axum::http::StatusCode::SERVICE_UNAVAILABLE
                }
            }
        })?
        .build())
}

fn first_test_extension(context: FrontendExtensionContext) -> anyhow::Result<FrontendRouteSet> {
    test_status_extension(context, "/test/frontend-route/one")
}

fn second_test_extension(context: FrontendExtensionContext) -> anyhow::Result<FrontendRouteSet> {
    test_status_extension(context, "/test/frontend-route/two")
}

fn duplicate_health_extension(
    context: FrontendExtensionContext,
) -> anyhow::Result<FrontendRouteSet> {
    test_status_extension(context, "/health")
}

fn duplicate_test_extension(context: FrontendExtensionContext) -> anyhow::Result<FrontendRouteSet> {
    test_status_extension(context, "/test/frontend-route/duplicate")
}

fn draining_extension(context: FrontendExtensionContext) -> anyhow::Result<FrontendRouteSet> {
    Ok(FrontendRouteSet::builder()
        .get("/test/frontend-route/draining", move || {
            let context = context.clone();
            async move {
                if context.is_ready() {
                    axum::http::StatusCode::OK
                } else {
                    axum::http::StatusCode::ACCEPTED
                }
            }
        })?
        .build())
}

fn test_status_extension(
    _context: FrontendExtensionContext,
    path: &str,
) -> anyhow::Result<FrontendRouteSet> {
    Ok(FrontendRouteSet::builder()
        .get(path.to_string(), || async {
            axum::http::StatusCode::NO_CONTENT
        })?
        .build())
}

async fn get_status(port: u16, path: &str) -> reqwest::StatusCode {
    reqwest::Client::new()
        .get(format!("http://localhost:{}{}", port, path))
        .send()
        .await
        .expect("request failed")
        .status()
}

fn build_error_message(builder: HttpServiceConfigBuilder) -> String {
    match builder.build() {
        Ok(_) => panic!("service build unexpectedly succeeded"),
        Err(err) => err.to_string(),
    }
}

#[tokio::test]
async fn test_frontend_route_extension_uses_live_frontend_state() {
    let cancel_token = Arc::new(CancellationToken::new());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let service = HttpService::builder()
        .port(port)
        .add_frontend_route_extension(readiness_extension)
        .build()
        .unwrap();

    assert!(
        service
            .route_docs()
            .iter()
            .any(|doc| doc.to_string() == "GET /test/frontend-route")
    );

    let running_service = service.clone();
    let service_token = cancel_token.clone();
    let handle = tokio::spawn(async move {
        running_service
            .run_with_listener((*service_token).clone(), listener)
            .await
            .unwrap();
    });
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;

    assert_eq!(
        get_status(port, "/test/frontend-route").await,
        reqwest::StatusCode::SERVICE_UNAVAILABLE
    );

    let mut card = dynamo_model_card::model_card::ModelDeploymentCard::default();
    card.display_name = "pending-llama".to_string();
    service
        .model_manager()
        .save_model_card("instance-pending", card)
        .unwrap();
    assert_eq!(
        get_status(port, "/test/frontend-route").await,
        reqwest::StatusCode::SERVICE_UNAVAILABLE,
        "card-only model registration must not make the extension report ready"
    );

    service
        .model_manager()
        .add_chat_completions_model("ready-llama", "abc", make_chat_engine())
        .unwrap();
    assert_eq!(
        get_status(port, "/test/frontend-route").await,
        reqwest::StatusCode::OK
    );

    let openapi = reqwest::Client::new()
        .get(format!("http://localhost:{}/openapi.json", port))
        .send()
        .await
        .expect("openapi request failed")
        .text()
        .await
        .expect("openapi body failed");
    assert!(openapi.contains("/test/frontend-route"));

    cancel_token.cancel();
    handle.abort();
}

#[test]
fn test_multiple_frontend_route_extensions_are_registered() {
    let service = HttpService::builder()
        .add_frontend_route_extension(first_test_extension)
        .add_frontend_route_extension(second_test_extension)
        .build()
        .unwrap();
    let route_doc_strings = service
        .route_docs()
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>();

    assert!(route_doc_strings.contains(&"GET /test/frontend-route/one".to_string()));
    assert!(route_doc_strings.contains(&"GET /test/frontend-route/two".to_string()));
}

#[test]
fn test_frontend_route_extension_rejects_builtin_route_conflict() {
    let error = build_error_message(
        HttpService::builder().add_frontend_route_extension(duplicate_health_extension),
    );

    assert!(
        error.contains("duplicate HTTP route registered: GET /health"),
        "unexpected error: {error}"
    );
}

#[test]
fn test_frontend_route_extension_rejects_extension_route_conflict() {
    let error = build_error_message(
        HttpService::builder()
            .add_frontend_route_extension(duplicate_test_extension)
            .add_frontend_route_extension(duplicate_test_extension),
    );

    assert!(
        error.contains("duplicate HTTP route registered: GET /test/frontend-route/duplicate"),
        "unexpected error: {error}"
    );
}

#[tokio::test]
async fn test_frontend_route_extension_stays_available_while_draining() {
    let cancel_token = Arc::new(CancellationToken::new());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let service = HttpService::builder()
        .port(port)
        .add_frontend_route_extension(draining_extension)
        .build()
        .unwrap();
    let state = service.state_clone();
    let inflight = state.acquire_inflight();

    let service_token = cancel_token.clone();
    let handle = tokio::spawn(async move {
        service
            .run_with_listener((*service_token).clone(), listener)
            .await
            .unwrap();
    });
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;

    cancel_token.cancel();
    wait_for_service_stage(&state, ServiceStage::Draining).await;

    assert_eq!(
        get_status(port, "/test/frontend-route/draining").await,
        reqwest::StatusCode::ACCEPTED
    );

    drop(inflight);
    handle.abort();
}

/// `DYN_DISABLE_FRONTEND_NVEXT` is the env-var mirror of the builder
/// flag. Unset -> builder default wins (on). Falsey strings -> on.
/// Truthy strings (`1` / `true` / `yes` / `on`, case-insensitive) ->
/// off, regardless of what the builder asked for.
#[test]
#[serial_test::serial]
fn test_dyn_disable_frontend_nvext_env_var_mirror() {
    use dynamo_runtime::config::environment_names::llm::DYN_DISABLE_FRONTEND_NVEXT;

    // Unset -> builder default (true) wins.
    temp_env::with_var_unset(DYN_DISABLE_FRONTEND_NVEXT, || {
        let on = HttpService::builder().enable_nvext(true).build().unwrap();
        assert!(on.state.nvext_enabled());
        let svc = HttpService::builder().build().unwrap();
        assert!(
            svc.state.nvext_enabled(),
            "unset env + default builder = on"
        );
    });

    // Explicit falsey -> still on (disable not requested).
    temp_env::with_var(DYN_DISABLE_FRONTEND_NVEXT, Some("false"), || {
        let svc = HttpService::builder().build().unwrap();
        assert!(
            svc.state.nvext_enabled(),
            "disable=false + default builder = on"
        );
    });

    // Explicit truthy -> off, even though the builder default is on.
    for truthy in ["true", "1", "yes", "on", "TRUE"] {
        temp_env::with_var(DYN_DISABLE_FRONTEND_NVEXT, Some(truthy), || {
            let svc = HttpService::builder().build().unwrap();
            assert!(
                !svc.state.nvext_enabled(),
                "disable={truthy:?} should override builder default to off"
            );
        });
    }

    // Builder=false short-circuits regardless of env.
    temp_env::with_var_unset(DYN_DISABLE_FRONTEND_NVEXT, || {
        let svc = HttpService::builder().enable_nvext(false).build().unwrap();
        assert!(
            !svc.state.nvext_enabled(),
            "builder=false wins even if disable is unset"
        );
    });
}

#[test]
fn test_backend_error_check_env_var() {
    assert_eq!(
        BackendErrorCheck::parse(Err(std::env::VarError::NotPresent)),
        BackendErrorCheck::Skip
    );
    assert_eq!(
        BackendErrorCheck::parse(Ok("0".to_string())),
        BackendErrorCheck::Skip
    );
    assert_eq!(
        BackendErrorCheck::parse(Ok("invalid".to_string())),
        BackendErrorCheck::Skip
    );
    assert_eq!(
        BackendErrorCheck::parse(Err(std::env::VarError::NotUnicode("500".into()))),
        BackendErrorCheck::Skip
    );
    assert_eq!(
        BackendErrorCheck::parse(Ok("500".to_string())),
        BackendErrorCheck::Bounded(Duration::from_millis(500))
    );
}

#[test]
fn test_sse_keep_alive_env_var() {
    assert_eq!(
        parse_sse_keep_alive(Err(std::env::VarError::NotPresent)),
        None
    );
    assert_eq!(parse_sse_keep_alive(Ok("0".to_string())), None);
    assert_eq!(
        parse_sse_keep_alive(Ok("5000".to_string())),
        Some(Duration::from_millis(5000))
    );
    assert_eq!(parse_sse_keep_alive(Ok("invalid".to_string())), None);

    #[cfg(unix)]
    {
        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;

        assert_eq!(
            parse_sse_keep_alive(Err(std::env::VarError::NotUnicode(OsString::from_vec(
                vec![0xff]
            ),))),
            None
        );
    }

    let interval = Duration::from_millis(u64::MAX);
    let expected = std::time::Instant::now()
        .checked_add(interval)
        .map(|_| interval);
    assert_eq!(parse_sse_keep_alive(Ok(u64::MAX.to_string())), expected);
}

#[test]
fn test_sse_keep_alive_for_deferred_response() {
    let configured = Duration::from_millis(5000);
    assert_eq!(
        effective_sse_keep_alive(Some(configured), true),
        Some(configured),
        "an explicit interval must win"
    );
    assert_eq!(
        effective_sse_keep_alive(None, true),
        Some(Duration::from_secs(15)),
        "a response that can suppress every data frame needs a heartbeat"
    );
    assert_eq!(
        effective_sse_keep_alive(None, false),
        None,
        "ordinary responses keep the opt-in behavior"
    );
}

#[test]
#[serial_test::serial]
fn generate_capabilities_follow_startup_gates() {
    install_readiness_formats();
    temp_env::with_vars(
        [
            (dynamo_generate_format::FORMAT_ENV, None),
            (VLLM_ENABLE_INFERENCE_V1_GENERATE_ENV, None::<&str>),
            (SGLANG_ENABLE_GENERATE_ENV, None),
        ],
        || {
            assert!(generate_engine_capabilities(false).unwrap().is_empty());
            assert_eq!(
                generate_engine_capabilities(true).unwrap(),
                vec![
                    VLLM_INFERENCE_V1_GENERATE_CAPABILITY,
                    SGLANG_GENERATE_CAPABILITY
                ]
            );

            for (variable, capability) in [
                (
                    VLLM_ENABLE_INFERENCE_V1_GENERATE_ENV,
                    VLLM_INFERENCE_V1_GENERATE_CAPABILITY,
                ),
                (SGLANG_ENABLE_GENERATE_ENV, SGLANG_GENERATE_CAPABILITY),
            ] {
                temp_env::with_var(variable, Some("1"), || {
                    assert_eq!(
                        generate_engine_capabilities(false).unwrap(),
                        vec![capability]
                    );
                });
            }
        },
    );
}

#[test]
#[serial_test::serial]
fn decisions_mount_both_routes_without_enabling_public_generate_capabilities() {
    temp_env::with_vars(
        [
            (VLLM_ENABLE_INFERENCE_V1_GENERATE_ENV, None::<&str>),
            (SGLANG_ENABLE_GENERATE_ENV, None),
            (HTTP_SVC_SYSTEMONE_PATH_ENV, None),
        ],
        || {
            let mut api = FrontendApiConfig::default();
            api.set_systemone_enabled(true);
            let service = HttpService::builder()
                .frontend_api_config(api)
                .enable_chat_endpoints(true)
                .build()
                .unwrap();

            assert!(generate_engine_capabilities(false).unwrap().is_empty());
            assert!(service.model_endpoint_enabled(EndpointType::SystemOne));
            assert!(!service.model_endpoint_enabled(EndpointType::Generate));
            let routes = service
                .route_docs()
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>();
            assert!(routes.contains(&"POST /v1/systemone".to_string()));
            assert!(routes.contains(&"POST /v1/decisions".to_string()));
            assert!(!routes.contains(&"POST /generate".to_string()));
            let state = service.state_clone();
            state
                .manager()
                .add_chat_completions_model(
                    "decision-model",
                    "chat-worker",
                    Arc::new(dynamo_discovery::engines::StreamingEngineAdapter::new(
                        dynamo_discovery::engines::make_echo_engine(),
                    )),
                )
                .unwrap();
            state
                .manager()
                .add_generate_model(
                    "decision-model",
                    "scoring-worker",
                    Arc::new(ReadinessOnlyEngine),
                )
                .unwrap();
            let model = state.manager().get_model("decision-model").unwrap();
            assert!(model.has_chat_engine());
            assert!(model.has_generate_engine());
            assert!(state.model_http_routes_ready(&model));
            assert!(
                service
                    .enable_model_endpoint(EndpointType::SystemOne, false)
                    .is_err()
            );
        },
    );
}

#[test]
#[serial_test::serial]
fn systemone_route_cannot_override_decisions() {
    temp_env::with_var(HTTP_SVC_SYSTEMONE_PATH_ENV, Some("/v1/decisions"), || {
        let mut api = FrontendApiConfig::default();
        api.set_systemone_enabled(true);
        let result = HttpService::builder().frontend_api_config(api).build();
        assert!(result.is_err());
    });
}

#[tokio::test]
#[serial_test::serial]
async fn decision_readiness_rejections_preserve_mounted_protocol_and_request_ids() {
    use tower::ServiceExt;

    for configured_path in [None, Some("/custom/decide")] {
        temp_env::async_with_vars(
            [(HTTP_SVC_SYSTEMONE_PATH_ENV, configured_path)],
            async move {
                let mut api = FrontendApiConfig::default();
                api.set_systemone_enabled(true);
                let service = HttpService::builder()
                    .frontend_api_config(api)
                    .build()
                    .unwrap();
                service.state().start_draining();
                let systemone_path = configured_path.unwrap_or("/v1/systemone");
                for (path, client_id) in [
                    (systemone_path, Some("readiness-request")),
                    ("/v1/decisions", Some("readiness-request")),
                    ("/v1/responses", Some("readiness-request")),
                    (systemone_path, None),
                    ("/v1/decisions", None),
                ] {
                    let mut request =
                        axum::http::Request::post(path).header("content-type", "application/json");
                    if let Some(client_id) = client_id {
                        request = request.header("x-request-id", client_id);
                    }
                    let response = service
                        .router
                        .clone()
                        .oneshot(request.body(Body::from("{}")).unwrap())
                        .await
                        .unwrap();
                    assert_eq!(
                        response.status(),
                        axum::http::StatusCode::SERVICE_UNAVAILABLE
                    );
                    if path != "/v1/responses" {
                        assert_eq!(response.headers()["x-dynamo-systemone-version"], "1");
                        let canonical_id = &response.headers()["x-typesafe-request-id"];
                        assert!(uuid::Uuid::parse_str(canonical_id.to_str().unwrap()).is_ok());
                        if let Some(client_id) = client_id {
                            assert_eq!(response.headers()["x-request-id"], client_id);
                        } else {
                            assert_eq!(&response.headers()["x-request-id"], canonical_id);
                        }
                    }
                    let body = axum::body::to_bytes(response.into_body(), 4096)
                        .await
                        .unwrap();
                    let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
                    if path == systemone_path {
                        assert_eq!(body["detail"], "Service is not ready");
                        assert_eq!(body["code"], "server_error");
                        assert!(body.get("error").is_none());
                    } else if path == "/v1/decisions" {
                        assert_eq!(body["error"]["message"], "Service is not ready");
                        assert_eq!(body["error"]["code"], "server_error");
                    } else {
                        assert_eq!(body["code"], 503);
                    }
                }
                let unmatched = service
                    .router
                    .clone()
                    .oneshot(
                        axum::http::Request::post(format!("{systemone_path}/not-registered"))
                            .body(Body::empty())
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                assert_eq!(unmatched.status(), axum::http::StatusCode::NOT_FOUND);
                assert_eq!(service.state().inflight_count(), 0);
            },
        )
        .await;
    }
}

#[tokio::test]
#[serial_test::serial]
async fn anthropic_readiness_rejections_preserve_envelope_and_request_ids() {
    use tower::ServiceExt;

    for configured_path in [None, Some("/custom/messages")] {
        temp_env::async_with_vars(
            [(HTTP_SVC_ANTHROPIC_PATH_ENV, configured_path)],
            async move {
                let service = HttpService::builder().build().unwrap();
                service.state().start_draining();
                let base = configured_path.unwrap_or("/v1/messages");
                let count_tokens = format!("{base}/count_tokens");
                for path in [base, count_tokens.as_str()] {
                    let response = service
                        .router
                        .clone()
                        .oneshot(
                            axum::http::Request::post(path)
                                .header("content-type", "application/json")
                                .header("anthropic-version", "2023-06-01")
                                .header("x-request-id", "anthropic-readiness")
                                .body(Body::from("{}"))
                                .unwrap(),
                        )
                        .await
                        .unwrap();
                    assert_eq!(
                        response.status(),
                        axum::http::StatusCode::SERVICE_UNAVAILABLE,
                        "{path}"
                    );
                    assert_eq!(response.headers()[header::CONNECTION], "close");
                    let request_id = response.headers()["request-id"]
                        .to_str()
                        .unwrap()
                        .to_owned();
                    // The server owns `request-id`; clients correlate with `x-request-id`.
                    assert!(uuid::Uuid::parse_str(&request_id).is_ok());
                    assert_eq!(response.headers()["x-request-id"], "anthropic-readiness");
                    let body = axum::body::to_bytes(response.into_body(), 4096)
                        .await
                        .unwrap();
                    let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
                    assert_eq!(body["type"], "error", "{path}: {body}");
                    assert_eq!(body["error"]["type"], "overloaded_error");
                    assert_eq!(body["error"]["message"], "Service is not ready");
                    assert_eq!(body["request_id"], request_id.as_str());
                }

                // Other inference routes keep the OpenAI body.
                let control = service
                    .router
                    .clone()
                    .oneshot(
                        axum::http::Request::post("/v1/chat/completions")
                            .header("content-type", "application/json")
                            .body(Body::from("{}"))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                assert_eq!(
                    control.status(),
                    axum::http::StatusCode::SERVICE_UNAVAILABLE
                );
                let body = axum::body::to_bytes(control.into_body(), 4096)
                    .await
                    .unwrap();
                let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
                assert_eq!(body["code"], 503);
                assert_ne!(body["type"], "error");
                assert_eq!(service.state().inflight_count(), 0);
            },
        )
        .await;
    }
}

#[test]
fn action_policy_with_enabled_route_is_http_ready() {
    let service = HttpService::builder().build().unwrap();
    let state = service.state_clone();
    let mut card = dynamo_model_card::model_card::ModelDeploymentCard::with_name_only("policy");
    card.model_type = dynamo_model_card::model_type::ModelType::Actions;
    card.worker_type = Some(dynamo_router_protocol::worker_type::WorkerType::Aggregated);
    let mut workers =
        dynamo_discovery::WorkerSet::new("test-ns".to_string(), "worker".to_string(), card);
    workers.set_action_engine(Arc::new(ReadinessOnlyEngine));
    state.manager().add_worker_set("policy", "test-ns", workers);
    // As the watcher does when the policy's card is added.
    service
        .enable_model_endpoint(EndpointType::Actions, true)
        .unwrap();

    let model = state.manager().get_model("policy").unwrap();
    assert!(model.has_action_engine());
    assert!(state.model_http_routes_ready(&model));
}

#[test]
#[serial_test::serial]
fn systemone_does_not_bypass_disabled_public_generate_route() {
    dynamo_generate_format::test_formats::install();
    let mut api = FrontendApiConfig::default();
    api.set_systemone_enabled(true);
    let service = HttpService::builder()
        .frontend_api_config(api)
        .enable_engine_apis(true)
        .build()
        .unwrap();
    let state = service.state_clone();
    let mut card = dynamo_model_card::model_card::ModelDeploymentCard::default();
    card.worker_type = Some(dynamo_router_protocol::worker_type::WorkerType::Aggregated);
    let mut workers = dynamo_discovery::WorkerSet::new("test-ns".into(), "worker".into(), card);
    workers.set_generate_engine(Arc::new(ReadinessOnlyEngine));
    state
        .manager()
        .add_worker_set("unsupported-generate", "test-ns", workers);
    let unsupported = state.manager().get_model("unsupported-generate").unwrap();
    assert!(!state.model_http_routes_ready(&unsupported));

    state
        .manager()
        .add_generate_model("generate-model", "worker", Arc::new(ReadinessOnlyEngine))
        .unwrap();
    let model = state.manager().get_model("generate-model").unwrap();
    assert!(state.model_http_routes_ready(&model));
    service
        .enable_model_endpoint(EndpointType::Generate, false)
        .unwrap();
    assert!(!state.model_http_routes_ready(&model));
}

#[test]
#[serial_test::serial]
fn generate_route_paths_use_overrides() {
    install_readiness_formats();
    temp_env::with_vars(
        [
            (VLLM_ENABLE_INFERENCE_V1_GENERATE_ENV, Some("1")),
            (HTTP_SVC_VLLM_GENERATE_PATH_ENV, Some("/native/vllm")),
            (SGLANG_ENABLE_GENERATE_ENV, Some("1")),
            (HTTP_SVC_SGLANG_GENERATE_PATH_ENV, Some("/native/sglang")),
            (dynamo_generate_format::FORMAT_ENV, None),
        ],
        || {
            let service = HttpService::builder().build().unwrap();
            let route_docs: Vec<_> = service
                .route_docs()
                .iter()
                .map(ToString::to_string)
                .collect();

            assert!(route_docs.contains(&"POST /native/vllm".to_string()));
            assert!(route_docs.contains(&"POST /native/sglang".to_string()));
            assert!(route_docs.contains(&"PUT /native/sglang".to_string()));
            assert!(!route_docs.contains(&"POST /generate".to_string()));
            assert!(!route_docs.contains(&"POST /inference/v1/generate".to_string()));
        },
    );
}

#[test]
fn generate_route_paths_reject_collisions() {
    install_readiness_formats();
    let error = resolve_generate_routes(["vllm", "sglang"].map(|name| {
        (
            dynamo_generate_format::named(name),
            "/native/shared".to_string(),
        )
    }))
    .err()
    .expect("duplicate path must fail");
    assert_eq!(
        error.to_string(),
        "duplicate Generate route path: /native/shared"
    );
}

#[test]
fn generate_route_path_validation_rejects_invalid_paths() {
    for path in ["", "native/vllm", "/:model", "/*path"] {
        assert!(validate_generate_route_path(path).is_err());
    }
}
