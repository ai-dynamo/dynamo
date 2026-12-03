// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Envoy `ext_proc` v3 gRPC client model selector.
//!
//! Speaks `envoy.service.ext_proc.v3.ExternalProcessor/Process` directly so
//! Dynamo frontends can talk to unmodified Envoy `ext_proc` model routers such
//! as NVIDIA Switchyard (`switchyard-preproc`) without requiring an Envoy or
//! agentgateway proxy in front.
//!
//! Operates in **request-phase-only** mode: it sends `RequestHeaders` and
//! `RequestBody` (with `end_of_stream: true`), reads the routing decision, and
//! immediately closes the gRPC stream before upstream generation starts so
//! Switchyard's `MAX_ACTIVE_STREAMS` concurrency slots are never tied up for
//! the lifetime of long-running SSE responses.

use std::sync::OnceLock;
use std::time::Duration;

use async_trait::async_trait;
use http::{HeaderName, HeaderValue};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::transport::{Channel, ClientTlsConfig, Endpoint};
use url::Url;

use crate::headers::HeaderFilter;
use crate::proto::envoy::config::core::v3::{
    HeaderMap as EnvoyHeaderMap, HeaderValue as EnvoyHeaderValue,
};
use crate::proto::envoy::extensions::filters::http::ext_proc::v3::processing_mode::BodySendMode;
use crate::proto::envoy::service::ext_proc::v3::common_response::ResponseStatus;
use crate::proto::envoy::service::ext_proc::v3::external_processor_client::ExternalProcessorClient;
use crate::proto::envoy::service::ext_proc::v3::{
    BodyMutation, CommonResponse, HeaderMutation, HttpBody, HttpHeaders, ImmediateResponse,
    ProcessingRequest, ProtocolConfiguration, body_mutation, processing_request,
    processing_response,
};
use crate::rewrite::extract_request_model;
use crate::types::{
    ModelCatalogView, ModelSelectionDecision, ModelSelectionError, ModelSelectionRequest,
    ModelSelector, SelectorInputs, VirtualModel,
};

/// Default header inspected on `ext_proc` header mutations (matches Switchyard
/// PreProc and GAIE `HTTPRoute` conventions).
pub const DEFAULT_EXT_PROC_MODEL_HEADER: &str = "x-gateway-model-name";

/// Configuration for [`ExtProcModelSelector`].
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExtProcSelectorConfig {
    /// gRPC endpoint URL of the `ext_proc` server (for example
    /// `http://switchyard-preproc:9002`).
    pub endpoint: Url,
    /// Virtual model IDs handled by this selector (default `["auto"]`).
    #[serde(default = "default_virtual_models")]
    pub virtual_models: Vec<String>,
    /// When `true`, consult the `ext_proc` server for every requested model.
    #[serde(default)]
    pub handle_all: bool,
    /// Header name to inspect in `HeaderMutation.set_headers` for the chosen
    /// model (default `x-gateway-model-name`). If absent, falls back to
    /// inspecting any rewritten `BodyMutation::Body` for a JSON `"model"` field.
    #[serde(default = "default_model_header")]
    pub model_header: String,
    /// Additional client header names forwarded in `RequestHeaders`.
    /// Credentials remain stripped unconditionally.
    #[serde(default)]
    pub forward_headers: Vec<String>,
    /// Optional TCP connect timeout for the underlying gRPC channel.
    #[serde(default = "default_connect_timeout_ms")]
    pub connect_timeout_ms: u64,
    /// Optional `:authority` pseudo-header sent in `RequestHeaders`.
    #[serde(default)]
    pub authority: Option<String>,
}

fn default_virtual_models() -> Vec<String> {
    vec!["auto".to_owned()]
}

fn default_model_header() -> String {
    DEFAULT_EXT_PROC_MODEL_HEADER.to_owned()
}

fn default_connect_timeout_ms() -> u64 {
    2_000
}

/// Tonic gRPC client implementing [`ModelSelector`] over Envoy `ext_proc` v3.
pub struct ExtProcModelSelector {
    endpoint: Endpoint,
    channel: OnceLock<Channel>,
    virtual_models: Vec<VirtualModel>,
    handle_all: bool,
    model_header: String,
    header_filter: HeaderFilter,
    authority: String,
}

impl ExtProcModelSelector {
    pub fn new(config: ExtProcSelectorConfig) -> Result<Self, String> {
        if !matches!(config.endpoint.scheme(), "http" | "https")
            || config.endpoint.host_str().is_none()
        {
            return Err(format!(
                "ext-proc endpoint must be an http(s) URL, got {}",
                config.endpoint
            ));
        }
        let model_header = config.model_header.trim().to_ascii_lowercase();
        if model_header.is_empty() {
            return Err("ext-proc model_header must be nonempty".to_owned());
        }
        let host = config
            .endpoint
            .host_str()
            .ok_or_else(|| format!("ext-proc endpoint missing host: {}", config.endpoint))?;
        let authority = config.authority.unwrap_or_else(|| host.to_owned());
        let mut endpoint = Endpoint::from_shared(config.endpoint.to_string())
            .map_err(|error| format!("invalid ext-proc gRPC endpoint: {error}"))?
            .connect_timeout(Duration::from_millis(config.connect_timeout_ms.max(1)));
        if config.endpoint.scheme() == "https" {
            let tls = ClientTlsConfig::new()
                .with_webpki_roots()
                .domain_name(host.to_owned());
            endpoint = endpoint
                .tls_config(tls)
                .map_err(|error| format!("configure ext-proc TLS: {error}"))?;
        }
        let virtual_models = config
            .virtual_models
            .into_iter()
            .filter(|id| !id.trim().is_empty())
            .map(VirtualModel::new)
            .collect();
        Ok(Self {
            endpoint,
            channel: OnceLock::new(),
            virtual_models,
            handle_all: config.handle_all,
            model_header,
            header_filter: HeaderFilter::new(config.forward_headers),
            authority,
        })
    }

    fn channel(&self) -> Channel {
        self.channel
            .get_or_init(|| self.endpoint.connect_lazy())
            .clone()
    }

    fn build_request_headers(&self, request: &ModelSelectionRequest<'_>) -> ProcessingRequest {
        let mut envoy_headers = vec![
            envoy_header(":method", "POST"),
            envoy_header(":path", request.path),
            envoy_header(":authority", &self.authority),
        ];
        for (key, value) in self.header_filter.extract(request.headers) {
            envoy_headers.push(envoy_header(&key, &value));
        }
        ProcessingRequest {
            request: Some(processing_request::Request::RequestHeaders(HttpHeaders {
                headers: Some(EnvoyHeaderMap {
                    headers: envoy_headers,
                }),
                end_of_stream: request.raw_body.is_none(),
            })),
            protocol_config: Some(ProtocolConfiguration {
                request_body_mode: BodySendMode::Buffered as i32,
                response_body_mode: BodySendMode::None as i32,
                send_body_without_waiting_for_header_response: false,
            }),
            ..Default::default()
        }
    }

    fn apply_common_response(
        &self,
        common: &CommonResponse,
        allow_body_mutation: bool,
        selected_model: &mut Option<String>,
        response_headers: &mut Vec<(HeaderName, HeaderValue)>,
    ) {
        if let Some(mutation) = &common.header_mutation {
            self.extract_header_mutation(mutation, selected_model, response_headers);
        }
        if allow_body_mutation
            && let Some(body_mutation) = &common.body_mutation
            && let Some(model) = extract_model_from_body_mutation(body_mutation)
        {
            // Only fall back to rewritten body model if the authoritative
            // header has not already named the target model.
            if selected_model.is_none() {
                *selected_model = Some(model);
            }
        }
    }

    fn extract_header_mutation(
        &self,
        mutation: &HeaderMutation,
        selected_model: &mut Option<String>,
        response_headers: &mut Vec<(HeaderName, HeaderValue)>,
    ) {
        for option in &mutation.set_headers {
            let Some(header) = &option.header else {
                continue;
            };
            let Some(value) = read_envoy_header_value(header) else {
                continue;
            };
            let trimmed = value.trim();
            if trimmed.is_empty() {
                continue;
            }
            if header.key.eq_ignore_ascii_case(&self.model_header) {
                *selected_model = Some(trimmed.to_owned());
            } else if header.key.to_ascii_lowercase().starts_with("x-switchyard-")
                && let (Ok(name), Ok(val)) = (
                    HeaderName::from_bytes(header.key.as_bytes()),
                    HeaderValue::from_str(trimmed),
                )
            {
                response_headers.push((name, val));
            }
        }
    }
}

fn envoy_header(key: &str, value: &str) -> EnvoyHeaderValue {
    EnvoyHeaderValue {
        key: key.to_owned(),
        value: String::new(),
        raw_value: value.as_bytes().to_vec(),
    }
}

fn read_envoy_header_value(header: &EnvoyHeaderValue) -> Option<&str> {
    if !header.raw_value.is_empty() {
        std::str::from_utf8(&header.raw_value).ok()
    } else if !header.value.is_empty() {
        Some(header.value.as_str())
    } else {
        None
    }
}

fn extract_model_from_body_mutation(mutation: &BodyMutation) -> Option<String> {
    match &mutation.mutation {
        Some(body_mutation::Mutation::Body(bytes)) => extract_request_model(bytes),
        Some(body_mutation::Mutation::StreamedResponse(streamed)) => {
            extract_request_model(&streamed.body)
        }
        _ => None,
    }
}

const MAX_IMMEDIATE_ERROR_BYTES: usize = 1024;

fn truncate_diagnostic(raw: &[u8]) -> String {
    let truncated = raw.len() > MAX_IMMEDIATE_ERROR_BYTES;
    let slice = &raw[..raw.len().min(MAX_IMMEDIATE_ERROR_BYTES)];
    let sanitized: String = String::from_utf8_lossy(slice)
        .trim()
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    if truncated {
        format!("{sanitized}... (truncated)")
    } else {
        sanitized
    }
}

fn immediate_response_error(immediate: &ImmediateResponse) -> ModelSelectionError {
    let status = immediate
        .status
        .as_ref()
        .map_or(500, |status| status.code as u16);
    let body = truncate_diagnostic(&immediate.body);
    let details = truncate_diagnostic(immediate.details.as_bytes());
    let message = if !body.is_empty() {
        body
    } else if !details.is_empty() {
        details
    } else {
        format!("ext_proc returned immediate HTTP {status}")
    };
    if (400..500).contains(&status) {
        ModelSelectionError::Rejected { status, message }
    } else {
        ModelSelectionError::Unavailable(format!("ext_proc HTTP {status}: {message}"))
    }
}

#[async_trait]
impl ModelSelector for ExtProcModelSelector {
    fn name(&self) -> &str {
        "ext-proc"
    }

    fn virtual_models(&self) -> &[VirtualModel] {
        &self.virtual_models
    }

    fn handles_model(&self, requested_model: &str) -> bool {
        self.handle_all
            || self
                .virtual_models
                .iter()
                .any(|model| model.id == requested_model)
    }

    fn required_inputs(&self) -> SelectorInputs {
        SelectorInputs::HEADERS | SelectorInputs::BODY
    }

    async fn select(
        &self,
        request: &ModelSelectionRequest<'_>,
        _catalog: &dyn ModelCatalogView,
    ) -> Result<ModelSelectionDecision, ModelSelectionError> {
        let mut client = ExternalProcessorClient::new(self.channel());
        let (tx, rx) = mpsc::channel::<ProcessingRequest>(4);

        tx.send(self.build_request_headers(request))
            .await
            .map_err(|error| ModelSelectionError::Unavailable(error.to_string()))?;

        let mut responses = client
            .process(ReceiverStream::new(rx))
            .await
            .map_err(|status| ModelSelectionError::Unavailable(status.to_string()))?
            .into_inner();

        let mut selected_model: Option<String> = None;
        let mut response_headers = Vec::new();

        // Phase 1: wait for RequestHeaders response.
        let header_resp = responses
            .message()
            .await
            .map_err(|status| ModelSelectionError::Unavailable(status.to_string()))?
            .ok_or_else(|| {
                ModelSelectionError::InvalidResponse(
                    "ext_proc stream closed before responding to RequestHeaders".to_owned(),
                )
            })?;

        let mut skip_body = header_resp
            .mode_override
            .as_ref()
            .is_some_and(|mode| mode.request_body_mode == BodySendMode::None as i32);

        match header_resp.response {
            Some(processing_response::Response::ImmediateResponse(immediate)) => {
                return Err(immediate_response_error(&immediate));
            }
            Some(processing_response::Response::RequestHeaders(headers_resp)) => {
                if let Some(common) = &headers_resp.response {
                    let replace = common.status == ResponseStatus::ContinueAndReplace as i32;
                    self.apply_common_response(
                        common,
                        replace,
                        &mut selected_model,
                        &mut response_headers,
                    );
                    if replace {
                        skip_body = true;
                    }
                }
            }
            other => {
                return Err(ModelSelectionError::InvalidResponse(format!(
                    "unexpected ext_proc response to RequestHeaders: {other:?}"
                )));
            }
        }

        if !skip_body && let Some(raw_body) = request.raw_body {
            let body_req = ProcessingRequest {
                request: Some(processing_request::Request::RequestBody(HttpBody {
                    body: raw_body.to_vec(),
                    end_of_stream: true,
                })),
                ..Default::default()
            };
            tx.send(body_req)
                .await
                .map_err(|error| ModelSelectionError::Unavailable(error.to_string()))?;

            // Drop sender so the server sees half-close once request phase finishes.
            drop(tx);

            let body_resp = responses
                .message()
                .await
                .map_err(|status| ModelSelectionError::Unavailable(status.to_string()))?
                .ok_or_else(|| {
                    ModelSelectionError::InvalidResponse(
                        "ext_proc stream closed before responding to RequestBody".to_owned(),
                    )
                })?;

            match body_resp.response {
                Some(processing_response::Response::ImmediateResponse(immediate)) => {
                    return Err(immediate_response_error(&immediate));
                }
                Some(processing_response::Response::RequestBody(body_resp)) => {
                    if let Some(common) = &body_resp.response {
                        self.apply_common_response(
                            common,
                            true,
                            &mut selected_model,
                            &mut response_headers,
                        );
                    }
                }
                other => {
                    return Err(ModelSelectionError::InvalidResponse(format!(
                        "unexpected ext_proc response to RequestBody: {other:?}"
                    )));
                }
            }
        } else {
            drop(tx);
        }

        let target = match selected_model {
            Some(model) => model,
            None => {
                let is_virtual = self
                    .virtual_models
                    .iter()
                    .any(|model| model.id == request.requested_model);
                if is_virtual {
                    return Err(ModelSelectionError::InvalidResponse(format!(
                        "ext_proc did not resolve virtual model `{}`",
                        request.requested_model
                    )));
                }
                request.requested_model.to_owned()
            }
        };
        let mut decision = ModelSelectionDecision::new(target);
        for (name, value) in response_headers {
            decision = decision.with_response_header(name, value);
        }
        Ok(decision)
    }
}

#[cfg(test)]
mod tests {
    use std::pin::Pin;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use http::{HeaderMap, HeaderName, HeaderValue};
    use tokio::net::TcpListener;
    use tokio_stream::wrappers::TcpListenerStream;
    use tokio_stream::{Stream, StreamExt};
    use tonic::transport::Server;
    use tonic::{Request, Response, Status, Streaming};

    use super::*;
    use crate::proto::envoy::config::core::v3::HeaderValueOption;
    use crate::proto::envoy::service::ext_proc::v3::external_processor_server::{
        ExternalProcessor, ExternalProcessorServer,
    };
    use crate::proto::envoy::service::ext_proc::v3::{
        BodyResponse, HeadersResponse, ProcessingResponse,
    };
    use crate::types::StaticCatalogView;

    /// Minimal Switchyard-like `ext_proc` server: inspects the request body and
    /// routes tool-failure prompts to the large model via `X-Gateway-Model-Name`.
    struct MockSwitchyardPreProc {
        active_streams: Arc<AtomicUsize>,
    }

    #[tonic::async_trait]
    impl ExternalProcessor for MockSwitchyardPreProc {
        type ProcessStream =
            Pin<Box<dyn Stream<Item = Result<ProcessingResponse, Status>> + Send + 'static>>;

        async fn process(
            &self,
            request: Request<Streaming<ProcessingRequest>>,
        ) -> Result<Response<Self::ProcessStream>, Status> {
            let mut inbound = request.into_inner();
            let active = self.active_streams.clone();
            active.fetch_add(1, Ordering::SeqCst);
            let (tx, rx) = mpsc::channel(4);

            tokio::spawn(async move {
                while let Some(Ok(msg)) = inbound.next().await {
                    match msg.request {
                        Some(processing_request::Request::RequestHeaders(_)) => {
                            let resp = ProcessingResponse {
                                response: Some(processing_response::Response::RequestHeaders(
                                    HeadersResponse {
                                        response: Some(CommonResponse::default()),
                                    },
                                )),
                                ..Default::default()
                            };
                            let _ = tx.send(Ok(resp)).await;
                        }
                        Some(processing_request::Request::RequestBody(body)) => {
                            let body_text = String::from_utf8_lossy(&body.body);
                            let chosen = if body_text.contains("MemoryError") {
                                "Qwen/Qwen3.5-397B-A17B"
                            } else {
                                "Qwen/Qwen3.5-27B"
                            };
                            let resp = ProcessingResponse {
                                response: Some(processing_response::Response::RequestBody(
                                    BodyResponse {
                                        response: Some(CommonResponse {
                                            header_mutation: Some(HeaderMutation {
                                                set_headers: vec![
                                                    HeaderValueOption {
                                                        header: Some(envoy_header(
                                                            "X-Gateway-Model-Name",
                                                            chosen,
                                                        )),
                                                        ..Default::default()
                                                    },
                                                    HeaderValueOption {
                                                        header: Some(envoy_header(
                                                            "X-Switchyard-Policy",
                                                            "efficient_first",
                                                        )),
                                                        ..Default::default()
                                                    },
                                                ],
                                                remove_headers: vec![],
                                            }),
                                            ..Default::default()
                                        }),
                                    },
                                )),
                                ..Default::default()
                            };
                            let _ = tx.send(Ok(resp)).await;
                        }
                        _ => {}
                    }
                }
                active.fetch_sub(1, Ordering::SeqCst);
            });

            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    #[tokio::test]
    async fn selects_model_via_switchyard_ext_proc_and_closes_stream_promptly() {
        let active_streams = Arc::new(AtomicUsize::new(0));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn({
            let active_streams = active_streams.clone();
            async move {
                Server::builder()
                    .add_service(ExternalProcessorServer::new(MockSwitchyardPreProc {
                        active_streams,
                    }))
                    .serve_with_incoming(TcpListenerStream::new(listener))
                    .await
                    .unwrap();
            }
        });

        let selector = ExtProcModelSelector::new(ExtProcSelectorConfig {
            endpoint: format!("http://{addr}").parse().unwrap(),
            virtual_models: vec!["auto".to_owned()],
            handle_all: false,
            model_header: DEFAULT_EXT_PROC_MODEL_HEADER.to_owned(),
            forward_headers: vec![],
            connect_timeout_ms: 2_000,
            authority: None,
        })
        .unwrap();

        let catalog = StaticCatalogView::new(["Qwen/Qwen3.5-27B", "Qwen/Qwen3.5-397B-A17B"]);
        let mut headers = HeaderMap::new();
        headers.insert(
            HeaderName::from_static("x-dynamo-session-id"),
            HeaderValue::from_static("sess-1"),
        );

        let neutral = ModelSelectionRequest::new("auto", "/v1/chat/completions", &headers)
            .with_raw_body(Some(
                br#"{"model":"auto","messages":[{"role":"user","content":"Say hello."}]}"#,
            ));
        let d1 = selector.select(&neutral, &catalog).await.unwrap();
        assert_eq!(d1.selected_model, "Qwen/Qwen3.5-27B");
        assert!(
            d1.response_headers
                .iter()
                .any(|(k, v)| k == "x-switchyard-policy" && v == "efficient_first")
        );

        let hard = ModelSelectionRequest::new("auto", "/v1/chat/completions", &headers)
            .with_raw_body(Some(
                br#"{"model":"auto","messages":[{"role":"tool","content":"MemoryError: OOM"}]}"#,
            ));
        let d2 = selector.select(&hard, &catalog).await.unwrap();
        assert_eq!(d2.selected_model, "Qwen/Qwen3.5-397B-A17B");

        // Verify streams closed cleanly once request phase finished.
        tokio::time::timeout(Duration::from_secs(2), async {
            while active_streams.load(Ordering::SeqCst) != 0 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("ext_proc streams did not close after request phase");

        server.abort();
    }

    #[derive(Clone, Copy)]
    enum MockBehavior {
        BodyRewriteOnly(&'static str),
        Immediate(u16, &'static str),
        ContinueAndReplace(&'static str),
        NoModelMutation,
    }

    struct ScriptedExtProc {
        behavior: MockBehavior,
    }

    #[tonic::async_trait]
    impl ExternalProcessor for ScriptedExtProc {
        type ProcessStream =
            Pin<Box<dyn Stream<Item = Result<ProcessingResponse, Status>> + Send + 'static>>;

        async fn process(
            &self,
            request: Request<Streaming<ProcessingRequest>>,
        ) -> Result<Response<Self::ProcessStream>, Status> {
            let mut inbound = request.into_inner();
            let behavior = self.behavior;
            let (tx, rx) = mpsc::channel(4);

            tokio::spawn(async move {
                while let Some(Ok(msg)) = inbound.next().await {
                    match msg.request {
                        Some(processing_request::Request::RequestHeaders(_)) => {
                            let resp = match behavior {
                                MockBehavior::Immediate(code, body) => ProcessingResponse {
                                    response: Some(
                                        processing_response::Response::ImmediateResponse(
                                            ImmediateResponse {
                                                status: Some(
                                                    crate::proto::envoy::r#type::v3::HttpStatus {
                                                        code: code as i32,
                                                    },
                                                ),
                                                body: body.as_bytes().to_vec(),
                                                ..Default::default()
                                            },
                                        ),
                                    ),
                                    ..Default::default()
                                },
                                MockBehavior::ContinueAndReplace(model) => {
                                    let rewritten =
                                        format!(r#"{{"model":"{model}","messages":[]}}"#);
                                    ProcessingResponse {
                                        response: Some(
                                            processing_response::Response::RequestHeaders(
                                                HeadersResponse {
                                                    response: Some(CommonResponse {
                                                        status: ResponseStatus::ContinueAndReplace
                                                            as i32,
                                                        body_mutation: Some(BodyMutation {
                                                            mutation: Some(
                                                                body_mutation::Mutation::Body(
                                                                    rewritten.into_bytes(),
                                                                ),
                                                            ),
                                                        }),
                                                        ..Default::default()
                                                    }),
                                                },
                                            ),
                                        ),
                                        ..Default::default()
                                    }
                                }
                                MockBehavior::BodyRewriteOnly(_)
                                | MockBehavior::NoModelMutation => ProcessingResponse {
                                    response: Some(processing_response::Response::RequestHeaders(
                                        HeadersResponse {
                                            response: Some(CommonResponse::default()),
                                        },
                                    )),
                                    ..Default::default()
                                },
                            };
                            let _ = tx.send(Ok(resp)).await;
                            if matches!(
                                behavior,
                                MockBehavior::Immediate(_, _) | MockBehavior::ContinueAndReplace(_)
                            ) {
                                break;
                            }
                        }
                        Some(processing_request::Request::RequestBody(_)) => match behavior {
                            MockBehavior::BodyRewriteOnly(model) => {
                                let rewritten = format!(r#"{{"model":"{model}","messages":[]}}"#);
                                let resp = ProcessingResponse {
                                    response: Some(processing_response::Response::RequestBody(
                                        BodyResponse {
                                            response: Some(CommonResponse {
                                                body_mutation: Some(BodyMutation {
                                                    mutation: Some(body_mutation::Mutation::Body(
                                                        rewritten.into_bytes(),
                                                    )),
                                                }),
                                                ..Default::default()
                                            }),
                                        },
                                    )),
                                    ..Default::default()
                                };
                                let _ = tx.send(Ok(resp)).await;
                            }
                            MockBehavior::NoModelMutation => {
                                let resp = ProcessingResponse {
                                    response: Some(processing_response::Response::RequestBody(
                                        BodyResponse {
                                            response: Some(CommonResponse::default()),
                                        },
                                    )),
                                    ..Default::default()
                                };
                                let _ = tx.send(Ok(resp)).await;
                            }
                            _ => {}
                        },
                        _ => {}
                    }
                }
            });

            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    #[tokio::test]
    async fn falls_back_to_body_mutation_model_when_header_not_set() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            Server::builder()
                .add_service(ExternalProcessorServer::new(ScriptedExtProc {
                    behavior: MockBehavior::BodyRewriteOnly("body-chosen-model"),
                }))
                .serve_with_incoming(TcpListenerStream::new(listener))
                .await
                .unwrap();
        });

        let selector = ExtProcModelSelector::new(ExtProcSelectorConfig {
            endpoint: format!("http://{addr}").parse().unwrap(),
            virtual_models: vec!["auto".to_owned()],
            handle_all: false,
            model_header: DEFAULT_EXT_PROC_MODEL_HEADER.to_owned(),
            forward_headers: vec![],
            connect_timeout_ms: 2_000,
            authority: None,
        })
        .unwrap();

        let catalog = StaticCatalogView::new(["body-chosen-model"]);
        let headers = HeaderMap::new();
        let req = ModelSelectionRequest::new("auto", "/v1/chat/completions", &headers)
            .with_raw_body(Some(br#"{"model":"auto","messages":[]}"#));
        let decision = selector.select(&req, &catalog).await.unwrap();
        assert_eq!(decision.selected_model, "body-chosen-model");

        server.abort();
    }

    #[tokio::test]
    async fn maps_immediate_response_4xx_to_rejected_and_5xx_to_unavailable() {
        for (status_code, expect_rejected) in [(403u16, true), (503u16, false)] {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let server = tokio::spawn(async move {
                Server::builder()
                    .add_service(ExternalProcessorServer::new(ScriptedExtProc {
                        behavior: MockBehavior::Immediate(status_code, "policy denied"),
                    }))
                    .serve_with_incoming(TcpListenerStream::new(listener))
                    .await
                    .unwrap();
            });

            let selector = ExtProcModelSelector::new(ExtProcSelectorConfig {
                endpoint: format!("http://{addr}").parse().unwrap(),
                virtual_models: vec!["auto".to_owned()],
                handle_all: false,
                model_header: DEFAULT_EXT_PROC_MODEL_HEADER.to_owned(),
                forward_headers: vec![],
                connect_timeout_ms: 2_000,
                authority: None,
            })
            .unwrap();

            let catalog = StaticCatalogView::new(["m1"]);
            let headers = HeaderMap::new();
            let req = ModelSelectionRequest::new("auto", "/v1/chat/completions", &headers)
                .with_raw_body(Some(br#"{"model":"auto"}"#));
            let err = selector.select(&req, &catalog).await.unwrap_err();
            if expect_rejected {
                assert!(
                    matches!(err, ModelSelectionError::Rejected { status: 403, .. }),
                    "expected Rejected 403, got {err:?}"
                );
            } else {
                assert!(
                    matches!(err, ModelSelectionError::Unavailable(_)),
                    "expected Unavailable, got {err:?}"
                );
            }

            server.abort();
        }
    }

    #[tokio::test]
    async fn ends_request_phase_on_continue_and_replace_and_rejects_unresolved_virtual_model() {
        // 1. CONTINUE_AND_REPLACE ends the request phase without expecting a RequestBody response.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let replace_server = tokio::spawn(async move {
            Server::builder()
                .add_service(ExternalProcessorServer::new(ScriptedExtProc {
                    behavior: MockBehavior::ContinueAndReplace("replaced-model"),
                }))
                .serve_with_incoming(TcpListenerStream::new(listener))
                .await
                .unwrap();
        });

        let selector = ExtProcModelSelector::new(ExtProcSelectorConfig {
            endpoint: format!("http://{addr}").parse().unwrap(),
            virtual_models: vec!["auto".to_owned()],
            handle_all: false,
            model_header: DEFAULT_EXT_PROC_MODEL_HEADER.to_owned(),
            forward_headers: vec![],
            connect_timeout_ms: 2_000,
            authority: None,
        })
        .unwrap();
        let catalog = StaticCatalogView::new(["replaced-model"]);
        let headers = HeaderMap::new();
        let req = ModelSelectionRequest::new("auto", "/v1/chat/completions", &headers)
            .with_raw_body(Some(br#"{"model":"auto"}"#));
        let decision = selector.select(&req, &catalog).await.unwrap();
        assert_eq!(decision.selected_model, "replaced-model");
        replace_server.abort();

        // 2. Unresolved virtual model returns InvalidResponse, while concrete pass-through under handle_all succeeds.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let noop_server = tokio::spawn(async move {
            Server::builder()
                .add_service(ExternalProcessorServer::new(ScriptedExtProc {
                    behavior: MockBehavior::NoModelMutation,
                }))
                .serve_with_incoming(TcpListenerStream::new(listener))
                .await
                .unwrap();
        });

        let selector = ExtProcModelSelector::new(ExtProcSelectorConfig {
            endpoint: format!("http://{addr}").parse().unwrap(),
            virtual_models: vec!["auto".to_owned()],
            handle_all: true,
            model_header: DEFAULT_EXT_PROC_MODEL_HEADER.to_owned(),
            forward_headers: vec![],
            connect_timeout_ms: 2_000,
            authority: None,
        })
        .unwrap();

        let err = selector.select(&req, &catalog).await.unwrap_err();
        assert!(matches!(err, ModelSelectionError::InvalidResponse(_)));

        let concrete =
            ModelSelectionRequest::new("concrete-model", "/v1/chat/completions", &headers)
                .with_raw_body(Some(br#"{"model":"concrete-model"}"#));
        let decision = selector.select(&concrete, &catalog).await.unwrap();
        assert_eq!(decision.selected_model, "concrete-model");
        noop_server.abort();
    }
}
