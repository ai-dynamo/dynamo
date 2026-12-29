// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::env::var;
use std::future::Future;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::sync::{Arc, LazyLock};
use std::time::Duration;

use axum::body::Body;
use axum::http::{StatusCode, Version, header};
use axum::response::IntoResponse;

use super::RouteDoc;
use super::frontend_extension::{
    FrontendExtensionContext, FrontendRouteExtension, FrontendRouteSet,
};
use crate::frontend_input::{
    FrontendCore, FrontendCoreConfig, FrontendHandle, SystemRoutes, admin_api_enabled_from_env,
    default_admin_host, default_admin_port, default_rl_port, log_http_response, rl_routes,
    spawn_admin_listener, spawn_admin_on_listener, spawn_rl_listener, system_trace_layer,
};
use crate::grpc::service::kserve::{
    has_kserve_ready_model, is_kserve_model_ready, is_named_kserve_model_ready,
    kserve_model_readiness,
};
use anyhow::Result;
use derive_builder::Builder;
use dynamo_discovery::{CommittedCatalog, Model, ModelManager, ModelReadiness, WorkerSet};
use dynamo_http_server::lifecycle::{
    InflightPermit, ServiceObserver, ServiceStage, echo_request_id_header, track_inflight_response,
};
use dynamo_http_server::server::{HttpServer, HttpServerConfig, listen_socket_addr};
use dynamo_lora::runtime::RuntimeLoraConfig;
use dynamo_metrics::request::Metrics;
use dynamo_model_card::endpoint_type::EndpointType;
use dynamo_model_card::model_type::ModelType;
use dynamo_model_card::reasoning_field::ReasoningField;
use dynamo_model_card::request_template::RequestTemplate;
use dynamo_runtime::DistributedRuntime;
use dynamo_runtime::config::env_is_truthy;
use dynamo_runtime::config::environment_names::llm as env_llm;
use dynamo_runtime::discovery::Discovery;
use dynamo_runtime::logging::make_inference_request_span;
use dynamo_runtime::metrics::tokio_perf::tokio_metrics_and_canary_loop;
use http_body_util::BodyExt;
use std::net::SocketAddr;
use tokio::sync::Semaphore;
use tokio::task::JoinHandle;
use tokio_rustls::TlsAcceptor;
use tokio_util::sync::CancellationToken;
use tower_http::{decompression::RequestDecompressionLayer, trace::TraceLayer};

use dynamo_frontend_protocols::openai::validate::DISABLE_OPENAI_STRICT_SCHEMA_VALIDATION;
use dynamo_model_card::frontend_config::{
    ChatTemplateDefaults, FrontendApiConfig, MediaRejectionConfig, MetricsConfig,
};

/// State used to select the error format for unmatched routes.
#[derive(Clone)]
struct UnmatchedRouteState {
    /// Base path of the Anthropic Messages API, or `None` when those endpoints
    /// are disabled and every miss belongs to the OpenAI surface.
    anthropic_path: Option<Arc<str>>,
}

/// Returns a protocol-compatible JSON `404` error response for an
/// unmatched route.
///
/// Requests under the configured Anthropic Messages path receive an Anthropic
/// error envelope. All other requests receive an OpenAI-compatible envelope.
async fn unmatched_route_fallback(
    axum::extract::State(state): axum::extract::State<UnmatchedRouteState>,
    method: axum::http::Method,
    uri: axum::http::Uri,
) -> axum::response::Response {
    match state.anthropic_path.as_deref() {
        Some(path) if path_within_namespace(uri.path(), path) => {
            super::anthropic::unmatched_route_response(&method, &uri)
        }
        _ => super::openai::unmatched_route_response(&method, &uri).into_response(),
    }
}

/// Returns a protocol-compatible JSON `404` error response for a mounted
/// inference route whose endpoint type is switched off.
///
/// The Anthropic Messages routes receive an Anthropic error envelope and a
/// Generate route the error body of its format. All other routes receive the
/// OpenAI-compatible error body.
fn disabled_endpoint_response(
    endpoint_type: EndpointType,
    request: &axum::extract::Request,
    generate_format: Option<&dynamo_generate_format::SharedFormat>,
) -> axum::response::Response {
    // Records the not-found failure once; the protocol bodies below must not record again.
    let (status, axum::Json(error)) = super::openai::disabled_endpoint_response(request.uri());
    if let Some(format) = generate_format {
        return super::format_generate::error_response(format, status, error.message());
    }
    if endpoint_type == EndpointType::AnthropicMessages {
        return super::anthropic::pre_route_rejection_response(
            request.headers(),
            status,
            error.message(),
        );
    }
    (status, axum::Json(error)).into_response()
}

/// Check the runtime flag on every request, rendering an error only on rejection.
/// `generate_format` is the route's own format on a Generate route, otherwise `None`.
fn with_endpoint_gate(
    route: axum::Router,
    state: Arc<State>,
    endpoint_type: EndpointType,
    generate_format: Option<dynamo_generate_format::SharedFormat>,
) -> axum::Router {
    route.route_layer(axum::middleware::from_fn(
        move |req: axum::extract::Request, next: axum::middleware::Next| {
            let rejection = if state.flags.get(&endpoint_type) {
                None
            } else {
                tracing::debug!("{} endpoints are disabled", endpoint_type.as_str());
                Some(disabled_endpoint_response(
                    endpoint_type,
                    &req,
                    generate_format.as_ref(),
                ))
            };

            async move {
                match rejection {
                    Some(response) => response,
                    None => next.run(req).await,
                }
            }
        },
    ))
}

/// Returns whether `path` is `namespace` or a route beneath it.
fn path_within_namespace(path: &str, namespace: &str) -> bool {
    let namespace = namespace.trim_end_matches('/');
    path.strip_prefix(namespace)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
}

fn draining_inference_response(version: Version) -> axum::response::Response {
    close_draining_connection(
        super::openai::ErrorMessage::_service_unavailable().into_response(),
        version,
    )
}

fn close_draining_connection(
    mut response: axum::response::Response,
    version: Version,
) -> axum::response::Response {
    if version <= Version::HTTP_11 {
        *response.version_mut() = version;
        // Do not let connection pools keep sending requests to a retiring frontend.
        response.headers_mut().insert(
            header::CONNECTION,
            header::HeaderValue::from_static("close"),
        );
    }
    response
}

/// Error protocol of a mounted inference route, used when a request is rejected
/// before the route's own error handling runs.
#[derive(Clone, Copy)]
enum MountedProtocol {
    Decision(dynamo_decisions::Dialect),
    Anthropic,
}

/// Non-OpenAI inference routes by matched path.
#[derive(Default)]
struct MountedProtocols(HashMap<String, MountedProtocol>);

impl MountedProtocols {
    fn get(
        &self,
        method: &axum::http::Method,
        extensions: &axum::http::Extensions,
    ) -> Option<MountedProtocol> {
        extensions
            .get::<axum::extract::MatchedPath>()
            .filter(|_| method == axum::http::Method::POST)
            .and_then(|path| self.0.get(path.as_str()))
            .copied()
    }
}

/// Renders a rejection in a non-OpenAI mounted protocol. The caller records the failure.
fn mounted_protocol_rejection(
    protocol: MountedProtocol,
    headers: &axum::http::HeaderMap,
    status: StatusCode,
    code: &str,
    message: &str,
) -> axum::response::Response {
    let dialect = match protocol {
        MountedProtocol::Decision(dialect) => dialect,
        MountedProtocol::Anthropic => {
            return super::anthropic::pre_route_rejection_response(headers, status, message);
        }
    };
    let decision_error =
        dynamo_decisions::DecisionError::new(dialect, status.as_u16(), code, message);
    let mut response = (status, axum::Json(decision_error.response_body())).into_response();
    let request_id = super::openai::get_or_create_request_id(headers);
    super::systemone::attach_request_ids(&mut response, &request_id);
    response
}

struct InferenceReadinessState {
    state: Arc<State>,
    mounted_protocols: Arc<MountedProtocols>,
}

impl InferenceReadinessState {
    fn rejection(&self, request: &axum::extract::Request) -> axum::response::Response {
        // Records the unavailable failure once; the protocol bodies below must not record again.
        let (status, axum::Json(error)) = super::openai::ErrorMessage::_service_unavailable();
        let Some(protocol) = self
            .mounted_protocols
            .get(request.method(), request.extensions())
        else {
            return draining_inference_response(request.version());
        };
        let response = mounted_protocol_rejection(
            protocol,
            request.headers(),
            status,
            "server_error",
            error.message(),
        );
        close_draining_connection(response, request.version())
    }
}

/// Admit inference through endpoint propagation and keep its permit until the
/// response body finishes or is dropped so shutdown can wait for streams.
async fn track_inflight_inference(
    axum::extract::State(readiness): axum::extract::State<Arc<InferenceReadinessState>>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    let state = &readiness.state;

    // Requests rejected during draining should not extend the drain window.
    // Requests may still arrive while upstream endpoints are being removed.
    if !state.accepts_inference() {
        return readiness.rejection(&request);
    }

    let permit = state.acquire_inflight();
    // Close the race where shutdown starts after the readiness check but
    // before this request is counted as inflight.
    if !state.accepts_inference() {
        drop(permit);
        return readiness.rejection(&request);
    }

    let response = next.run(request).await;
    track_inflight_response(response, permit)
}

struct ZstdLimitState {
    limit: usize,
    mounted_protocols: Arc<MountedProtocols>,
}

impl ZstdLimitState {
    /// Records the failure once and renders it in the mounted route's protocol.
    fn payload_too_large(&self, parts: &axum::http::request::Parts) -> axum::response::Response {
        let (status, axum::Json(error)) = super::openai::payload_too_large_error();
        match self.mounted_protocols.get(&parts.method, &parts.extensions) {
            Some(protocol) => mounted_protocol_rejection(
                protocol,
                &parts.headers,
                status,
                "invalid_request_error",
                error.message(),
            ),
            None => (status, axum::Json(error)).into_response(),
        }
    }
}

/// Reads the encoded body before the route runs, so a wire-limit overrun is
/// rejected once, in the route's protocol, before any route error handling.
async fn limit_zstd_request_body(
    axum::extract::State(zstd): axum::extract::State<Arc<ZstdLimitState>>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    let Some(encoding) = request.headers().get(header::CONTENT_ENCODING) else {
        return next.run(request).await;
    };
    if !encoding.as_bytes().eq_ignore_ascii_case(b"zstd") {
        return next.run(request).await;
    }

    let (mut parts, mut body) = request.into_parts();
    if parts
        .headers
        .get(header::CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok()?.parse::<u64>().ok())
        .is_some_and(|length| length > zstd.limit as u64)
    {
        return zstd.payload_too_large(&parts);
    }

    // Coalesce frames so many small chunks do not each keep their own buffer.
    let mut encoded = bytes::BytesMut::new();
    let mut read_error = None;
    while let Some(frame) = body.frame().await {
        match frame {
            Ok(frame) => {
                let Ok(data) = frame.into_data() else {
                    continue;
                };
                if encoded.len() + data.len() > zstd.limit {
                    return zstd.payload_too_large(&parts);
                }
                encoded.extend_from_slice(&data);
            }
            Err(error) => {
                read_error = Some(error);
                break;
            }
        }
    }
    // Replay the prefix and then the read error, so the route handles it as before.
    let encoded = encoded.freeze();
    let body = match read_error {
        None => Body::from(encoded),
        Some(error) => Body::from_stream(futures::stream::iter([Ok(encoded), Err(error)])),
    };

    // tower-http expects a lowercase token.
    parts.headers.insert(
        header::CONTENT_ENCODING,
        header::HeaderValue::from_static("zstd"),
    );
    next.run(axum::extract::Request::from_parts(parts, body))
        .await
}

/// HTTP service shared state
pub struct State {
    metrics: Arc<Metrics>,
    manager: Arc<ModelManager>,
    discovery_client: Arc<dyn Discovery>,
    service_observer: Arc<ServiceObserver>,
    flags: StateFlags,
    model_readiness_policy: ModelReadinessPolicy,
    cancel_token: CancellationToken,
    // Frontend API behavior read by request handlers after the service is built.
    runtime_lora_config: RuntimeLoraConfig,
    frontend_api_config: FrontendApiConfig,
    responses_api_enabled: bool,
    anthropic_api_enabled: bool,
    generate_capabilities: Vec<&'static str>,
    nvext_enabled: bool,
    sse_keep_alive: Option<Duration>,
    streaming_backend_error_check: BackendErrorCheck,
    pub(super) migration_limit: u32,
    systemone_admission: Arc<Semaphore>,
    systemone_preflight_admission: Arc<Semaphore>,
    systemone_max_inflight_branches: usize,
    systemone_max_input_tokens: usize,
    systemone_request_timeout: Duration,
}

const DEFAULT_SYSTEMONE_MAX_INFLIGHT_BRANCHES: usize = 256;
const DEFAULT_SYSTEMONE_MAX_INPUT_TOKENS: usize = 65_536;
const MAX_SYSTEMONE_INFLIGHT_BRANCHES: usize = 4096;
const MAX_SYSTEMONE_INPUT_TOKENS: usize = 1_048_576;
const MAX_SYSTEMONE_REQUEST_TIMEOUT_SECS: usize = 3600;
const SYSTEMONE_MAX_CONCURRENT_PREFLIGHT: usize = 4;

fn bounded_systemone_limit(env_name: &'static str, default: usize, maximum: usize) -> usize {
    match std::env::var(env_name) {
        Ok(value) => match value.parse::<usize>() {
            Ok(parsed) if parsed > 0 => {
                if parsed > maximum {
                    tracing::warn!(
                        env = env_name,
                        requested = parsed,
                        effective = maximum,
                        "lowering configured System One limit"
                    );
                } else if parsed > default {
                    tracing::warn!(
                        env = env_name,
                        effective = parsed,
                        default,
                        "raising System One resource limit above the default"
                    );
                }
                parsed.min(maximum)
            }
            _ => {
                tracing::warn!(
                    env = env_name,
                    value,
                    default,
                    "ignoring invalid System One limit"
                );
                default
            }
        },
        Err(std::env::VarError::NotPresent) => default,
        Err(error) => {
            tracing::warn!(env = env_name, %error, default, "ignoring invalid System One limit");
            default
        }
    }
}

#[derive(Clone, Default)]
enum ModelReadinessPolicy {
    #[default]
    Http,
    Kserve(Option<RequestTemplate>),
}

/// Typed config needed only to construct HTTP shared state.
struct StateConfig {
    model_readiness_policy: ModelReadinessPolicy,
    runtime_lora_config: RuntimeLoraConfig,
    frontend_api_config: FrontendApiConfig,
    responses_api_enabled: bool,
    anthropic_api_enabled: bool,
    generate_capabilities: Vec<&'static str>,
    nvext_enabled: bool,
    sse_keep_alive: Option<Duration>,
    streaming_backend_error_check: BackendErrorCheck,
    migration_limit: u32,
}

fn parse_sse_keep_alive(value: Result<String, std::env::VarError>) -> Option<Duration> {
    let value = match value {
        Ok(value) => value,
        Err(std::env::VarError::NotPresent) => return None,
        Err(error @ std::env::VarError::NotUnicode(_)) => {
            tracing::warn!(
                env = env_llm::DYN_HTTP_SSE_KEEP_ALIVE_INTERVAL_MS,
                %error,
                "ignoring invalid SSE keep-alive interval"
            );
            return None;
        }
    };

    match value.parse::<u64>() {
        Ok(0) => None,
        Ok(milliseconds) => {
            let interval = Duration::from_millis(milliseconds);
            if std::time::Instant::now().checked_add(interval).is_some() {
                Some(interval)
            } else {
                tracing::warn!(
                    env = env_llm::DYN_HTTP_SSE_KEEP_ALIVE_INTERVAL_MS,
                    value,
                    "ignoring SSE keep-alive interval outside the platform range"
                );
                None
            }
        }
        Err(error) => {
            tracing::warn!(
                env = env_llm::DYN_HTTP_SSE_KEEP_ALIVE_INTERVAL_MS,
                value,
                %error,
                "ignoring invalid SSE keep-alive interval"
            );
            None
        }
    }
}

fn sse_keep_alive_from_env() -> Option<Duration> {
    parse_sse_keep_alive(std::env::var(env_llm::DYN_HTTP_SSE_KEEP_ALIVE_INTERVAL_MS))
}

fn warn_runtime_lora_inactivity_timeout(enabled: bool) {
    if enabled && let Some(timeout) = super::disconnect::backend_stream_inactivity() {
        tracing::warn!(
            env = env_llm::DYN_HTTP_BACKEND_STREAM_TIMEOUT_SECS,
            transport_inactivity_secs = timeout.as_secs(),
            http_body_monitor_secs = timeout.as_secs().saturating_mul(2),
            "Backend inactivity timeout also bounds silent runtime LoRA resolution/load gaps and quarantines the worker on expiry; size it for cold loads and configure separate resolver/load and client/ingress deadlines"
        );
    }
}

const DEFERRED_RESPONSE_KEEP_ALIVE: Duration = Duration::from_secs(15);

fn effective_sse_keep_alive(
    configured: Option<Duration>,
    response_can_defer_all_output: bool,
) -> Option<Duration> {
    configured.or(response_can_defer_all_output.then_some(DEFERRED_RESPONSE_KEEP_ALIVE))
}

/// How a handler waits on the backend stream before committing the HTTP status.
///
/// Non-streaming handlers always wait for the first event because they need it
/// to build the response, as does audio speech. The streaming chat, completions,
/// responses, and Anthropic messages handlers use the service-wide policy from
/// [`State::streaming_backend_error_check`], except runtime LoRA requests always
/// wait for the first event so resolver/load failures precede HTTP 200.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendErrorCheck {
    /// Commit the status immediately and hand the stream to the client
    /// untouched. A backend error that arrives afterwards surfaces as an SSE
    /// error frame behind an HTTP 200.
    Skip,
    /// Wait at most this long for the first non-annotation event. An error
    /// within the window maps to its HTTP status; once the window elapses the
    /// stream is handed over as with `Skip`.
    Bounded(Duration),
    /// Wait for the first non-annotation event however long it takes, so a
    /// backend error before the first item always maps to its HTTP status.
    UntilFirstEvent,
}

impl BackendErrorCheck {
    /// Policy from `DYN_HTTP_PRE_COMMIT_ERROR_PEEK_MS`: unset or `0` is `Skip`;
    /// any other value is `Bounded` for that many milliseconds. A value that
    /// cannot be read is `Skip` and warns, so a typo does not silently disable
    /// the peek someone meant to turn on.
    fn from_env() -> Self {
        Self::parse(std::env::var(env_llm::DYN_HTTP_PRE_COMMIT_ERROR_PEEK_MS))
    }

    fn parse(value: Result<String, std::env::VarError>) -> Self {
        let value = match value {
            Ok(value) => value,
            Err(std::env::VarError::NotPresent) => return Self::Skip,
            Err(error @ std::env::VarError::NotUnicode(_)) => {
                tracing::warn!(
                    env = env_llm::DYN_HTTP_PRE_COMMIT_ERROR_PEEK_MS,
                    %error,
                    "ignoring invalid pre-commit error peek window"
                );
                return Self::Skip;
            }
        };

        match value.parse::<u64>() {
            Ok(0) => Self::Skip,
            Ok(milliseconds) => Self::Bounded(Duration::from_millis(milliseconds)),
            Err(error) => {
                tracing::warn!(
                    env = env_llm::DYN_HTTP_PRE_COMMIT_ERROR_PEEK_MS,
                    value,
                    %error,
                    "ignoring invalid pre-commit error peek window"
                );
                Self::Skip
            }
        }
    }
}

#[derive(Default, Debug)]
struct StateFlags {
    chat_endpoints_enabled: AtomicBool,
    cmpl_endpoints_enabled: AtomicBool,
    embeddings_endpoints_enabled: AtomicBool,
    classify_endpoints_enabled: AtomicBool,
    rerank_endpoints_enabled: AtomicBool,
    pooling_endpoints_enabled: AtomicBool,
    images_endpoints_enabled: AtomicBool,
    videos_endpoints_enabled: AtomicBool,
    audios_endpoints_enabled: AtomicBool,
    transcriptions_endpoints_enabled: AtomicBool,
    realtime_endpoints_enabled: AtomicBool,
    actions_endpoints_enabled: AtomicBool,
    responses_endpoints_enabled: AtomicBool,
    anthropic_endpoints_enabled: AtomicBool,
    generate_endpoints_enabled: AtomicBool,
    systemone_endpoints_enabled: AtomicBool,
    batch_endpoints_enabled: AtomicBool,
}

impl StateFlags {
    pub fn get(&self, endpoint_type: &EndpointType) -> bool {
        match endpoint_type {
            EndpointType::Chat => self.chat_endpoints_enabled.load(Ordering::Relaxed),
            EndpointType::Completion => self.cmpl_endpoints_enabled.load(Ordering::Relaxed),
            EndpointType::Embedding => self.embeddings_endpoints_enabled.load(Ordering::Relaxed),
            EndpointType::Classify => self.classify_endpoints_enabled.load(Ordering::Relaxed),
            EndpointType::Rerank => self.rerank_endpoints_enabled.load(Ordering::Relaxed),
            EndpointType::Pooling => self.pooling_endpoints_enabled.load(Ordering::Relaxed),
            EndpointType::Images => self.images_endpoints_enabled.load(Ordering::Relaxed),
            EndpointType::Videos => self.videos_endpoints_enabled.load(Ordering::Relaxed),
            EndpointType::Audios => self.audios_endpoints_enabled.load(Ordering::Relaxed),
            EndpointType::Transcriptions => self
                .transcriptions_endpoints_enabled
                .load(Ordering::Relaxed),
            EndpointType::Realtime => self.realtime_endpoints_enabled.load(Ordering::Relaxed),
            EndpointType::Actions => self.actions_endpoints_enabled.load(Ordering::Relaxed),
            EndpointType::Responses => self.responses_endpoints_enabled.load(Ordering::Relaxed),
            EndpointType::AnthropicMessages => {
                self.anthropic_endpoints_enabled.load(Ordering::Relaxed)
            }
            EndpointType::Generate => self.generate_endpoints_enabled.load(Ordering::Relaxed),
            EndpointType::SystemOne => self.systemone_endpoints_enabled.load(Ordering::Relaxed),
            EndpointType::Batch => self.batch_endpoints_enabled.load(Ordering::Relaxed),
        }
    }

    pub fn set(&self, endpoint_type: &EndpointType, enabled: bool) {
        match endpoint_type {
            EndpointType::Chat => self
                .chat_endpoints_enabled
                .store(enabled, Ordering::Relaxed),
            EndpointType::Completion => self
                .cmpl_endpoints_enabled
                .store(enabled, Ordering::Relaxed),
            EndpointType::Embedding => self
                .embeddings_endpoints_enabled
                .store(enabled, Ordering::Relaxed),
            EndpointType::Classify => self
                .classify_endpoints_enabled
                .store(enabled, Ordering::Relaxed),
            EndpointType::Rerank => self
                .rerank_endpoints_enabled
                .store(enabled, Ordering::Relaxed),
            EndpointType::Pooling => self
                .pooling_endpoints_enabled
                .store(enabled, Ordering::Relaxed),
            EndpointType::Images => self
                .images_endpoints_enabled
                .store(enabled, Ordering::Relaxed),
            EndpointType::Videos => self
                .videos_endpoints_enabled
                .store(enabled, Ordering::Relaxed),
            EndpointType::Audios => self
                .audios_endpoints_enabled
                .store(enabled, Ordering::Relaxed),
            EndpointType::Transcriptions => self
                .transcriptions_endpoints_enabled
                .store(enabled, Ordering::Relaxed),
            EndpointType::Realtime => self
                .realtime_endpoints_enabled
                .store(enabled, Ordering::Relaxed),
            EndpointType::Actions => self
                .actions_endpoints_enabled
                .store(enabled, Ordering::Relaxed),
            EndpointType::Responses => self
                .responses_endpoints_enabled
                .store(enabled, Ordering::Relaxed),
            EndpointType::AnthropicMessages => self
                .anthropic_endpoints_enabled
                .store(enabled, Ordering::Relaxed),
            EndpointType::Generate => self
                .generate_endpoints_enabled
                .store(enabled, Ordering::Relaxed),
            EndpointType::SystemOne => self
                .systemone_endpoints_enabled
                .store(enabled, Ordering::Relaxed),
            EndpointType::Batch => self
                .batch_endpoints_enabled
                .store(enabled, Ordering::Relaxed),
        }
    }
}

impl State {
    fn from_frontend(frontend: &FrontendHandle, config: StateConfig) -> Self {
        let systemone_max_inflight_branches = bounded_systemone_limit(
            env_llm::DYN_SYSTEMONE_MAX_INFLIGHT_BRANCHES,
            DEFAULT_SYSTEMONE_MAX_INFLIGHT_BRANCHES,
            MAX_SYSTEMONE_INFLIGHT_BRANCHES,
        );
        Self {
            manager: frontend.catalog().clone(),
            metrics: frontend.request_metrics().clone(),
            discovery_client: frontend.discovery().clone(),
            service_observer: frontend.lifecycle().observer().clone(),
            nvext_enabled: config.nvext_enabled,
            flags: StateFlags {
                chat_endpoints_enabled: AtomicBool::new(false),
                cmpl_endpoints_enabled: AtomicBool::new(false),
                embeddings_endpoints_enabled: AtomicBool::new(false),
                classify_endpoints_enabled: AtomicBool::new(false),
                rerank_endpoints_enabled: AtomicBool::new(false),
                pooling_endpoints_enabled: AtomicBool::new(false),
                images_endpoints_enabled: AtomicBool::new(false),
                videos_endpoints_enabled: AtomicBool::new(false),
                audios_endpoints_enabled: AtomicBool::new(false),
                transcriptions_endpoints_enabled: AtomicBool::new(false),
                realtime_endpoints_enabled: AtomicBool::new(false),
                actions_endpoints_enabled: AtomicBool::new(false),
                responses_endpoints_enabled: AtomicBool::new(false),
                anthropic_endpoints_enabled: AtomicBool::new(false),
                generate_endpoints_enabled: AtomicBool::new(false),
                systemone_endpoints_enabled: AtomicBool::new(false),
                batch_endpoints_enabled: AtomicBool::new(false),
            },
            model_readiness_policy: config.model_readiness_policy,
            cancel_token: frontend.cancel_token().clone(),
            runtime_lora_config: config.runtime_lora_config,
            frontend_api_config: config.frontend_api_config,
            responses_api_enabled: config.responses_api_enabled,
            anthropic_api_enabled: config.anthropic_api_enabled,
            generate_capabilities: config.generate_capabilities,
            sse_keep_alive: config.sse_keep_alive,
            streaming_backend_error_check: config.streaming_backend_error_check,
            migration_limit: config.migration_limit,
            systemone_admission: Arc::new(Semaphore::new(systemone_max_inflight_branches)),
            systemone_preflight_admission: Arc::new(Semaphore::new(
                SYSTEMONE_MAX_CONCURRENT_PREFLIGHT,
            )),
            systemone_max_inflight_branches,
            systemone_max_input_tokens: bounded_systemone_limit(
                env_llm::DYN_SYSTEMONE_MAX_INPUT_TOKENS,
                DEFAULT_SYSTEMONE_MAX_INPUT_TOKENS,
                MAX_SYSTEMONE_INPUT_TOKENS,
            ),
            systemone_request_timeout: Duration::from_secs(bounded_systemone_limit(
                env_llm::DYN_SYSTEMONE_REQUEST_TIMEOUT_SECS,
                300,
                MAX_SYSTEMONE_REQUEST_TIMEOUT_SECS,
            ) as u64),
        }
    }

    /// Get the Prometheus [`Metrics`] object which tracks request counts and inflight requests
    pub fn metrics_clone(&self) -> Arc<Metrics> {
        self.metrics.clone()
    }

    pub fn manager(&self) -> &ModelManager {
        Arc::as_ref(&self.manager)
    }

    pub fn manager_clone(&self) -> Arc<ModelManager> {
        self.manager.clone()
    }

    pub(crate) fn systemone_admission(&self) -> Arc<Semaphore> {
        self.systemone_admission.clone()
    }

    pub(crate) fn systemone_max_inflight_branches(&self) -> usize {
        self.systemone_max_inflight_branches
    }

    pub(crate) fn systemone_preflight_admission(&self) -> Arc<Semaphore> {
        self.systemone_preflight_admission.clone()
    }

    pub(crate) fn systemone_max_input_tokens(&self) -> usize {
        self.systemone_max_input_tokens
    }

    pub(crate) fn systemone_request_timeout(&self) -> Duration {
        self.systemone_request_timeout
    }

    pub(crate) fn systemone_enabled(&self) -> bool {
        self.frontend_api_config.systemone_enabled()
    }

    pub(crate) fn runtime_lora_config(&self) -> &RuntimeLoraConfig {
        &self.runtime_lora_config
    }

    pub fn discovery(&self) -> Arc<dyn Discovery> {
        self.discovery_client.clone()
    }

    pub fn service_observer(&self) -> Arc<ServiceObserver> {
        self.service_observer.clone()
    }

    pub fn service_stage(&self) -> ServiceStage {
        self.service_observer.stage()
    }

    pub fn is_ready(&self) -> bool {
        self.service_observer.is_ready()
    }

    /// Inference remains admissible during endpoint propagation, after readiness fails.
    pub fn accepts_inference(&self) -> bool {
        self.service_observer.accepts_inference()
    }

    /// Fail readiness so upstream routing can withdraw this endpoint before the drain.
    pub fn start_propagating(&self) {
        self.service_observer.start_propagating();
    }

    fn worker_set_http_ready(&self, worker_set: &WorkerSet) -> bool {
        let routes = worker_set.engine_model_types().as_endpoint_types();
        let mut routes = routes
            .into_iter()
            .filter(|endpoint| match endpoint {
                EndpointType::Responses => self.responses_api_enabled,
                EndpointType::AnthropicMessages => self.anthropic_api_enabled,
                _ => true,
            })
            .peekable();

        let systemone = self.systemone_enabled() && worker_set.has_decision_engine();
        let generate = worker_set.has_generate_engine()
            && self
                .generate_capabilities
                .iter()
                .any(|capability| worker_set.supports_runtime_capability(capability));

        (routes.peek().is_some() || systemone || generate)
            && routes.all(|endpoint| self.flags.get(&endpoint))
            && (!systemone || self.flags.get(&EndpointType::SystemOne))
            && (!generate || self.flags.get(&EndpointType::Generate))
    }

    /// Whether one routable worker set has all of its applicable HTTP routes ready.
    pub(crate) fn model_http_routes_ready(&self, model: &Model) -> bool {
        model.has_ready_worker_set(|workers| self.worker_set_http_ready(workers))
    }

    pub(super) fn is_model_serving_ready(
        &self,
        catalog: &CommittedCatalog,
        name: &str,
        model: &Model,
    ) -> bool {
        match &self.model_readiness_policy {
            ModelReadinessPolicy::Http => self.model_http_routes_ready(model),
            ModelReadinessPolicy::Kserve(template) if name.is_empty() => {
                is_kserve_model_ready(catalog, name, template.as_ref())
            }
            ModelReadinessPolicy::Kserve(_) => is_named_kserve_model_ready(model),
        }
    }

    pub(super) fn serving_ready_models<'a>(
        &'a self,
        catalog: &'a CommittedCatalog,
    ) -> impl Iterator<Item = &'a str> {
        catalog
            .request_models()
            .filter(|(name, model)| self.is_model_serving_ready(catalog, name, model))
            .map(|(name, _)| name)
    }

    pub(super) fn model_readiness(
        &self,
        catalog: &CommittedCatalog,
        model: &Model,
    ) -> ModelReadiness {
        const HTTP_REASON: &str = "model HTTP inference routes are not ready";
        let mut readiness = match &self.model_readiness_policy {
            ModelReadinessPolicy::Kserve(template) => {
                kserve_model_readiness(catalog, model, template.as_ref())
            }
            ModelReadinessPolicy::Http => {
                let has_engine = Cell::new(false);
                let mut readiness = model.readiness(
                    |workers| {
                        if workers.has_any_serving_engine() {
                            has_engine.set(true);
                        }
                        self.worker_set_http_ready(workers)
                    },
                    HTTP_REASON,
                );
                if readiness.reason.as_deref() == Some(HTTP_REASON) && !has_engine.get() {
                    readiness.reason = Some("model has no usable serving engine".into());
                }
                readiness
            }
        };
        if !self.is_ready()
            && readiness
                .namespaces
                .values()
                .any(|namespace| namespace.ready)
        {
            readiness.ready = false;
            readiness.reason = Some(format!("frontend is {}", self.service_stage()));
        }
        readiness
    }

    pub(super) fn has_any_serving_ready_model(&self) -> bool {
        let catalog = self.manager().catalog_snapshot();
        match &self.model_readiness_policy {
            ModelReadinessPolicy::Http => self.serving_ready_models(&catalog).next().is_some(),
            ModelReadinessPolicy::Kserve(template) => {
                has_kserve_ready_model(&catalog, template.as_ref())
            }
        }
    }

    pub fn start_draining(&self) {
        self.service_observer.start_draining();
    }

    pub fn start_stopping(&self) {
        self.service_observer.start_stopping();
    }

    pub fn acquire_inflight(&self) -> InflightPermit {
        self.service_observer.acquire_inflight()
    }

    pub fn inflight_count(&self) -> u64 {
        self.service_observer.inflight_count()
    }

    pub async fn wait_inflight_zero_or_timeout(&self, timeout: Duration) -> bool {
        self.service_observer
            .wait_inflight_zero_or_timeout(timeout)
            .await
    }

    /// Check if the service is shutting down
    pub fn is_cancelled(&self) -> bool {
        self.cancel_token.is_cancelled()
    }

    /// Master switch for the `nvext` extension protocol (see
    /// `environment_names::llm::DYN_DISABLE_FRONTEND_NVEXT`).
    #[inline]
    pub fn nvext_enabled(&self) -> bool {
        self.nvext_enabled
    }

    /// Get the cancellation token
    pub fn cancel_token(&self) -> &CancellationToken {
        &self.cancel_token
    }

    /// Interval for SSE comment frames while the response stream is idle.
    ///
    /// Disabled by default because some OpenAI-compatible clients do not
    /// ignore SSE comments. Provider-facing deployments can opt in with
    /// `DYN_HTTP_SSE_KEEP_ALIVE_INTERVAL_MS`.
    pub fn sse_keep_alive(&self) -> Option<Duration> {
        self.sse_keep_alive
    }

    /// Interval for a response that can intentionally suppress all generated
    /// data frames while it waits to decide which output field owns the text.
    /// Keep the configured interval when present; otherwise use Axum's standard
    /// 15-second heartbeat so proxies and clients do not see an idle connection.
    pub fn sse_keep_alive_for_response(
        &self,
        response_can_defer_all_output: bool,
    ) -> Option<Duration> {
        effective_sse_keep_alive(self.sse_keep_alive, response_can_defer_all_output)
    }

    /// How the streaming chat, completions, responses, and Anthropic messages
    /// handlers wait for the first backend event before committing the HTTP
    /// status.
    pub fn streaming_backend_error_check(&self) -> BackendErrorCheck {
        self.streaming_backend_error_check
    }

    /// Returns true if Anthropic billing preamble stripping is enabled.
    pub fn strip_anthropic_preamble_enabled(&self) -> bool {
        self.frontend_api_config.anthropic().strip_preamble()
    }

    /// Returns true if streaming tool call dispatch is enabled.
    ///
    /// When enabled, the chat completions streaming path emits `event: tool_call_dispatch`
    /// SSE events for each complete tool call, letting clients start processing tool calls
    /// before `finish_reason="tool_calls"` arrives.
    pub fn streaming_tool_dispatch_enabled(&self) -> bool {
        self.frontend_api_config
            .streaming_dispatch()
            .tool_dispatch()
    }

    /// Returns true if streaming reasoning dispatch is enabled.
    ///
    /// When enabled, the chat completions streaming path accumulates reasoning tokens and
    /// emits a single `event: reasoning_dispatch` SSE event with the complete reasoning
    /// block once thinking ends (DeepSeek-R1, Qwen3, etc.).
    pub fn streaming_reasoning_dispatch_enabled(&self) -> bool {
        self.frontend_api_config
            .streaming_dispatch()
            .reasoning_dispatch()
    }

    /// Response field used for emitted OpenAI-compatible reasoning content.
    pub fn reasoning_field(&self) -> ReasoningField {
        self.frontend_api_config.reasoning_field()
    }

    pub fn media_rejection(&self) -> MediaRejectionConfig {
        self.frontend_api_config.media_rejection()
    }

    pub fn chat_template_defaults(&self) -> &ChatTemplateDefaults {
        self.frontend_api_config.chat_template_defaults()
    }
}

#[derive(Clone)]
pub struct HttpService {
    // The state we share with every request handler
    state: Arc<State>,

    router: axum::Router,
    port: u16,
    host: String,
    enable_tls: bool,
    tls_cert_path: Option<PathBuf>,
    tls_key_path: Option<PathBuf>,
    tls_client_ca_cert_path: Option<PathBuf>,
    route_docs: Vec<RouteDoc>,
    /// RL worker discovery router, served on a dedicated port when enabled.
    rl_router: Option<axum::Router>,
    rl_port: u16,
    /// Runtime phase-one notification, before graceful tasks release their guards.
    shutdown_token: Option<CancellationToken>,
    /// Repeated process-shutdown signal that skips graceful waiting.
    force_shutdown_token: CancellationToken,
    /// Time to keep serving after readiness fails so upstream endpoints converge.
    propagation_delay: Duration,
    /// Admin routes, served on their own listener when enabled.
    admin: Option<AdminListener>,
    frontend_load_target: Option<FrontendLoadTarget>,
    /// Shared frontend state (metrics registry, DRT metrics attachment,
    /// lifecycle, and catalog) created for standalone use.
    frontend: Arc<FrontendHandle>,
}

/// Lean HTTP transport constructed by a frontend host.
///
/// The host owns TLS setup, metrics registration, the model catalog, load
/// publishing, admin and RL listeners, and two-phase graceful drain.
#[derive(Clone)]
pub(crate) struct HostedHttpService {
    state: Arc<State>,
    router: axum::Router,
    port: u16,
    host: String,
    tls: Option<TlsAcceptor>,
    route_docs: Vec<RouteDoc>,
}

impl HostedHttpService {
    pub(crate) fn route_docs(&self) -> &[RouteDoc] {
        &self.route_docs
    }

    pub(crate) fn sync_model_endpoints(&self, served: &mut ModelType) -> Result<()> {
        sync_model_endpoints_for_state(&self.state, served)
    }

    pub(crate) fn enable_in_process_model_endpoints(&self) -> Result<()> {
        for endpoint_type in EndpointType::all() {
            if !matches!(endpoint_type, EndpointType::Batch | EndpointType::SystemOne) {
                enable_endpoint_for_state(&self.state, endpoint_type, true)?;
            }
        }
        Ok(())
    }

    pub(crate) async fn run(self, shutdown: impl Future<Output = Duration>) -> Result<()> {
        let server =
            HttpServer::prepare_with_tls(self.router, &self.host, self.port, self.tls, None)
                .await?;
        server.serve_with_shutdown(shutdown).await
    }
}

/// Admin routes and the address they are served on.
#[derive(Clone)]
struct AdminListener {
    router: axum::Router,
    addr: SocketAddr,
}

/// Where this service publishes frontend load.
#[derive(Clone)]
struct FrontendLoadTarget {
    runtime: DistributedRuntime,
    namespace: String,
}

#[derive(Clone, Builder)]
#[builder(pattern = "owned", build_fn(private, name = "build_internal"))]
pub struct HttpServiceConfig {
    /// Replacement worker attempts per eligible realtime transcription socket.
    #[builder(default)]
    migration_limit: u32,

    #[builder(default = "8787")]
    port: u16,

    #[builder(setter(into), default = "String::from(\"0.0.0.0\")")]
    host: String,

    #[builder(default = "false")]
    enable_tls: bool,

    #[builder(default = "None")]
    tls_cert_path: Option<PathBuf>,

    #[builder(default = "None")]
    tls_key_path: Option<PathBuf>,

    #[builder(default = "None")]
    tls_client_ca_cert_path: Option<PathBuf>,

    /// Metrics naming config used when initializing the HTTP service metrics registry.
    #[builder(default)]
    metrics_config: MetricsConfig,

    /// Additional system routes merged with the built-in health, metrics, and model routes.
    /// Each extension is invoked with a read-only [`FrontendExtensionContext`].
    #[builder(default)]
    frontend_route_extensions: Vec<FrontendRouteExtension>,

    #[builder(default = "false")]
    enable_chat_endpoints: bool,

    #[builder(default = "false")]
    enable_cmpl_endpoints: bool,

    #[builder(default = "true")]
    enable_embeddings_endpoints: bool,

    #[builder(default = "true")]
    enable_responses_endpoints: bool,

    #[builder(default = "true")]
    enable_anthropic_endpoints: bool,

    /// OpenAI-compatible Batch API placeholders. Disabled by default until
    /// batch storage and job lifecycle support are implemented; when enabled,
    /// the placeholder handlers return 501.
    #[builder(default = "false")]
    enable_batch_endpoints: bool,

    /// Internal Batch Gateway origin. When set, expose the complete Batch API through this frontend.
    #[builder(default = "None")]
    batch_gateway_url: Option<String>,

    /// Experimental engine-native Generate APIs. **Disabled by default**. The
    /// builder flag mounts both vLLM `/inference/v1/generate` and SGLang
    /// `/generate`; the backend-specific `DYN_*_ENABLE_*` variables mount one.
    /// Capability-scoped discovery prevents either opaque request envelope from
    /// reaching the other backend. Disabled routes return 404.
    #[builder(default = "false")]
    enable_engine_apis: bool,

    /// API behavior config retained in HTTP state for route and streaming decisions.
    #[builder(default)]
    frontend_api_config: FrontendApiConfig,

    #[builder(default = "None")]
    request_template: Option<RequestTemplate>,

    #[builder(default, setter(custom))]
    model_readiness_policy: ModelReadinessPolicy,

    #[builder(default = "None")]
    discovery: Option<Arc<dyn Discovery>>,

    #[builder(default = "None")]
    cancel_token: Option<CancellationToken>,

    /// Start propagation separately from a direct service stop or transport teardown.
    #[builder(default = "None")]
    shutdown_token: Option<CancellationToken>,

    /// Optional force-shutdown signal. Once cancelled, propagation and inflight
    /// waits are skipped and open connections receive no remaining grace period.
    #[builder(default = "CancellationToken::new()")]
    force_shutdown_token: CancellationToken,

    /// Delay between failing readiness and rejecting new inference requests.
    #[builder(default)]
    propagation_delay: Duration,

    /// When set, the `/metrics` endpoint will also expose metrics from the
    /// DRT's registry tree (anything created via `metrics().create*()`).
    #[builder(default = "None")]
    drt_metrics: Option<dynamo_runtime::metrics::MetricsRegistry>,

    /// When set (e.g. DRT discovery), router metrics (dynamo_router_* with router_id label)
    /// are registered using discovery.instance_id() and exposed on /metrics.
    #[builder(default = "None")]
    drt_discovery: Option<Arc<dyn Discovery>>,

    /// When true, serve the RL worker discovery API on `rl_port`.
    #[builder(default = "false")]
    enable_rl: bool,

    /// Master switch for the `nvext` extension protocol. Default `true`;
    /// env-truthy `DYN_DISABLE_FRONTEND_NVEXT` overrides to `false`.
    #[builder(default = "true")]
    enable_nvext: bool,

    /// Serve `/router_policy` (including its busy-threshold subresource) and the
    /// legacy `/busy_threshold` API on the admin listener. Default `false`;
    /// env-truthy `DYN_ENABLE_FRONTEND_ADMIN_API` also enables it.
    #[builder(default = "false")]
    enable_admin_api: bool,

    /// Port for the RL worker discovery listener. Defaults to `DYN_RL_PORT` or 8001.
    #[builder(default = "default_rl_port()")]
    rl_port: u16,

    /// Host for the admin listener. Defaults to `DYN_FRONTEND_ADMIN_HOST` or `127.0.0.1`.
    #[builder(setter(into), default = "default_admin_host()")]
    admin_host: String,

    /// Port for the admin listener. Defaults to `DYN_FRONTEND_ADMIN_PORT` or 8002.
    #[builder(default = "default_admin_port()")]
    admin_port: u16,

    /// Distributed runtime used by the RL worker discovery API and to publish
    /// frontend load to the Pool Relay.
    #[builder(default = "None")]
    runtime: Option<DistributedRuntime>,

    /// Exact Dynamo namespace the frontend was configured with (`--namespace`).
    /// See [`frontend_load_namespace`](crate::frontend_input::frontend_load::frontend_load_namespace).
    #[builder(default = "None")]
    namespace: Option<String>,

    /// Interval for SSE comment frames while a streaming response is idle.
    /// Defaults to `DYN_HTTP_SSE_KEEP_ALIVE_INTERVAL_MS` when not set explicitly.
    #[builder(setter(strip_option), default = "sse_keep_alive_from_env()")]
    sse_keep_alive: Option<Duration>,

    /// How the streaming chat, completions, responses, and Anthropic messages
    /// handlers wait for the first backend event before committing the HTTP
    /// status. Defaults to `DYN_HTTP_PRE_COMMIT_ERROR_PEEK_MS` when not set
    /// explicitly.
    #[builder(default = "BackendErrorCheck::from_env()")]
    streaming_backend_error_check: BackendErrorCheck,
}

impl HttpService {
    pub fn builder() -> HttpServiceConfigBuilder {
        HttpServiceConfigBuilder::default()
    }

    /// The registry this service's own metrics (`dynamo_frontend_*` and the
    /// rest) are registered into. Public only for the integration tests in
    /// `tests/http_metrics.rs`.
    #[doc(hidden)]
    pub fn prometheus_registry(&self) -> &prometheus::Registry {
        self.frontend.registry()
    }

    pub fn state_clone(&self) -> Arc<State> {
        self.state.clone()
    }

    pub fn state(&self) -> &State {
        Arc::as_ref(&self.state)
    }

    pub fn model_manager(&self) -> &ModelManager {
        self.state().manager()
    }

    #[cfg(test)]
    pub(crate) fn sync_model_endpoints(&self, served: &mut ModelType) -> Result<()> {
        sync_model_endpoints_for_state(&self.state, served)
    }

    /// Observe the runtime's phase-one signal while its transport is still available.
    /// The token passed to run() remains an independent service stop or teardown signal.
    pub fn with_runtime_shutdown(mut self, runtime: &DistributedRuntime) -> Self {
        self.shutdown_token = Some(runtime.child_token());
        self.force_shutdown_token = runtime.force_shutdown_token();
        self.propagation_delay = propagation_delay_from_env();
        self
    }

    pub async fn spawn(&self, cancel_token: CancellationToken) -> JoinHandle<Result<()>> {
        let this = self.clone();
        tokio::spawn(async move { this.run(cancel_token).await })
    }

    pub async fn run(&self, cancel_token: CancellationToken) -> Result<()> {
        self.run_inner(cancel_token, None, None).await
    }

    /// Like [`spawn`], but uses a caller-provided pre-bound listener. Closes the TOCTOU
    /// port-allocation gap for tests that need to know the bound port up front.
    ///
    /// [`spawn`]: HttpService::spawn
    pub async fn spawn_with_listener(
        &self,
        cancel_token: CancellationToken,
        listener: tokio::net::TcpListener,
    ) -> JoinHandle<Result<()>> {
        let this = self.clone();
        tokio::spawn(async move { this.run_with_listener(cancel_token, listener).await })
    }

    /// Like [`run`], but serves on a caller-provided pre-bound listener instead of
    /// binding `{host}:{port}` internally.
    ///
    /// [`run`]: HttpService::run
    pub async fn run_with_listener(
        &self,
        cancel_token: CancellationToken,
        listener: tokio::net::TcpListener,
    ) -> Result<()> {
        self.run_inner(cancel_token, Some(listener), None).await
    }

    async fn run_inner(
        &self,
        cancel_token: CancellationToken,
        listener: Option<tokio::net::TcpListener>,
        admin_listener: Option<tokio::net::TcpListener>,
    ) -> Result<()> {
        if self.tls_client_ca_cert_path.is_some() && !self.enable_tls {
            anyhow::bail!("TLS must be enabled when a client CA certificate is configured");
        }

        let server = HttpServer::prepare(
            self.router.clone(),
            HttpServerConfig {
                host: self.host.clone(),
                port: self.port,
                enable_tls: self.enable_tls,
                tls_cert_path: self.tls_cert_path.clone(),
                tls_key_path: self.tls_key_path.clone(),
                tls_client_ca_cert_path: self.tls_client_ca_cert_path.clone(),
            },
            listener,
        )
        .await?;
        // Telemetry continues during drain and stops on every service exit path.
        let publisher_cancel = CancellationToken::new();
        let _publisher_guard = publisher_cancel.clone().drop_guard();

        self.spawn_admin_listener_if_configured(
            &cancel_token,
            server.tls_acceptor(),
            admin_listener,
        )?;
        self.spawn_rl_listener_if_configured(&cancel_token).await?;

        // Spawn canary after all fallible startup so it won't leak on early errors
        tokio::spawn(tokio_metrics_and_canary_loop(cancel_token.clone()));
        self.start_frontend_load_publisher(&publisher_cancel);

        server
            .serve_until(
                self.state.service_observer(),
                self.state.cancel_token().clone(),
                self.wait_to_drain(&cancel_token),
                &self.force_shutdown_token,
            )
            .await?;
        cancel_token.cancel();
        Ok(())
    }

    /// Give upstream routing time to observe runtime shutdown. Direct service stops bypass the wait.
    async fn wait_to_drain(&self, stop: &CancellationToken) {
        if let Some(start) = &self.shutdown_token {
            tokio::select! {
                biased;
                _ = stop.cancelled() => {}
                _ = start.cancelled() => {
                    if !self.propagation_delay.is_zero() {
                        self.state.start_propagating();
                        tracing::info!(delay = ?self.propagation_delay, "waiting for endpoint propagation");
                        stop.run_until_cancelled(tokio::time::sleep(self.propagation_delay)).await;
                    }
                }
            }
        } else {
            stop.cancelled().await;
        }
    }

    fn start_frontend_load_publisher(&self, cancel_token: &CancellationToken) {
        if !dynamo_state_sync::load::serving_load_publishing_enabled() {
            return;
        }
        let Some(target) = &self.frontend_load_target else {
            return;
        };
        let observer = self.state.service_observer();
        crate::frontend_input::frontend_load::start_frontend_load_publisher(
            target.runtime.clone(),
            target.namespace.clone(),
            self.state.manager_clone(),
            self.state.metrics_clone(),
            move || observer.is_ready(),
            cancel_token.child_token(),
        );
    }

    /// Serves the admin routes on their own listener, with the same TLS settings as
    /// the HTTP service.
    fn spawn_admin_listener_if_configured(
        &self,
        cancel_token: &CancellationToken,
        tls: Option<tokio_rustls::TlsAcceptor>,
        listener: Option<tokio::net::TcpListener>,
    ) -> Result<()> {
        let Some(admin) = &self.admin else {
            return Ok(());
        };
        match listener {
            Some(listener) => {
                spawn_admin_on_listener(admin.router.clone(), listener, tls, cancel_token)
            }
            None => spawn_admin_listener(admin.router.clone(), admin.addr, tls, cancel_token),
        }
    }

    async fn spawn_rl_listener_if_configured(
        &self,
        cancel_token: &CancellationToken,
    ) -> Result<()> {
        let Some(rl_router) = self.rl_router.clone() else {
            return Ok(());
        };
        spawn_rl_listener(rl_router, &self.host, self.rl_port, cancel_token).await
    }

    /// Documentation of exposed HTTP endpoints
    pub fn route_docs(&self) -> &[RouteDoc] {
        &self.route_docs
    }

    /// Updates runtime availability for model-backed endpoints.
    ///
    /// Batch API availability is configured when the service is built and cannot be changed here.
    pub fn enable_model_endpoint(&self, endpoint_type: EndpointType, enable: bool) -> Result<()> {
        enable_endpoint_for_state(&self.state, endpoint_type, enable)
    }

    #[cfg(test)]
    pub(crate) fn model_endpoint_enabled(&self, endpoint_type: EndpointType) -> bool {
        self.state.flags.get(&endpoint_type)
    }
}

/// Read the endpoint propagation delay. Zero skips the propagation window.
/// An unset or invalid value uses the five-second default.
pub(crate) fn propagation_delay_from_env() -> Duration {
    const DEFAULT_SECS: u64 = 5;
    let secs = std::env::var(env_llm::DYN_FRONTEND_PROPAGATION_DELAY_SECS)
        .ok()
        .map_or(DEFAULT_SECS, |value| {
            value.parse().unwrap_or_else(|_| {
                tracing::warn!(%value, "Invalid frontend propagation delay; using 5 seconds");
                DEFAULT_SECS
            })
        });
    Duration::from_secs(secs)
}

/// Environment variable to set the models endpoint path (default: `/v1/models`)
static HTTP_SVC_MODELS_PATH_ENV: &str = "DYN_HTTP_SVC_MODELS_PATH";
/// Environment variable to set the chat completions endpoint path (default: `/v1/chat/completions`)
static HTTP_SVC_CHAT_PATH_ENV: &str = "DYN_HTTP_SVC_CHAT_PATH";
/// Environment variable to set the completions endpoint path (default: `/v1/completions`)
static HTTP_SVC_CMP_PATH_ENV: &str = "DYN_HTTP_SVC_CMP_PATH";
/// Environment variable to set the embeddings endpoint path (default: `/v1/embeddings`)
static HTTP_SVC_EMB_PATH_ENV: &str = "DYN_HTTP_SVC_EMB_PATH";
/// Environment variable to set the classify endpoint path (default: `/v1/classify`)
static HTTP_SVC_CLASSIFY_PATH_ENV: &str = "DYN_HTTP_SVC_CLASSIFY_PATH";
/// Environment variable to set the rerank endpoint path (default: `/v1/rerank`)
static HTTP_SVC_RERANK_PATH_ENV: &str = "DYN_HTTP_SVC_RERANK_PATH";
/// Environment variable to set the pooling endpoint path (default: `/v1/pooling`)
static HTTP_SVC_POOLING_PATH_ENV: &str = "DYN_HTTP_SVC_POOLING_PATH";
/// Environment variable to set the responses endpoint path (default: `/v1/responses`)
static HTTP_SVC_RESPONSES_PATH_ENV: &str = "DYN_HTTP_SVC_RESPONSES_PATH";
/// Environment variable to set the batch files endpoint path (default: `/v1/files`)
static HTTP_SVC_FILES_PATH_ENV: &str = "DYN_HTTP_SVC_FILES_PATH";
/// Environment variable to set the batches endpoint path (default: `/v1/batches`)
static HTTP_SVC_BATCHES_PATH_ENV: &str = "DYN_HTTP_SVC_BATCHES_PATH";
/// Environment variable to set the anthropic messages endpoint path (default: `/v1/messages`)
static HTTP_SVC_ANTHROPIC_PATH_ENV: &str = "DYN_HTTP_SVC_ANTHROPIC_PATH";
/// Environment variable to enable the experimental vLLM-compatible
/// `/inference/v1/generate` endpoint. Truthy value opts in; disabled by default.
pub(super) static VLLM_ENABLE_INFERENCE_V1_GENERATE_ENV: &str =
    "DYN_VLLM_ENABLE_INFERENCE_V1_GENERATE";

/// Environment variable to set the vLLM Generate endpoint path
/// (default: `/inference/v1/generate`).
pub(super) static HTTP_SVC_VLLM_GENERATE_PATH_ENV: &str = "DYN_HTTP_SVC_VLLM_GENERATE_PATH";
/// Environment variable to enable the experimental SGLang-compatible
/// `/generate` endpoint. Truthy value opts in; disabled by default.
pub(super) static SGLANG_ENABLE_GENERATE_ENV: &str = "DYN_SGLANG_ENABLE_GENERATE";
/// Environment variable to set the SGLang Generate endpoint path
/// (default: `/generate`).
pub(super) static HTTP_SVC_SGLANG_GENERATE_PATH_ENV: &str = "DYN_HTTP_SVC_SGLANG_GENERATE_PATH";
/// Environment variable to set the System One endpoint path (default: `/v1/systemone`).
pub(super) static HTTP_SVC_SYSTEMONE_PATH_ENV: &str = "DYN_HTTP_SVC_SYSTEMONE_PATH";
/// The engine-native generate capabilities enabled by environment switches or
/// `enable_engine_apis`.
pub(crate) fn generate_engine_capabilities(enable_engine_apis: bool) -> Result<Vec<&'static str>> {
    Ok(configured_generate_routes(enable_engine_apis)?
        .iter()
        .map(|(_, format)| format.capability())
        .collect())
}

fn enable_endpoint_for_state(
    state: &State,
    endpoint_type: EndpointType,
    enable: bool,
) -> Result<()> {
    if matches!(endpoint_type, EndpointType::Batch | EndpointType::SystemOne) {
        anyhow::bail!(
            "{} endpoint availability is fixed when the HTTP service is built",
            endpoint_type.as_str()
        );
    }

    state.flags.set(&endpoint_type, enable);
    tracing::info!(
        "{} endpoints {}",
        endpoint_type.as_str(),
        if enable { "enabled" } else { "disabled" }
    );
    Ok(())
}

fn sync_model_endpoints_for_state(state: &State, served: &mut ModelType) -> Result<()> {
    // One pass over the catalog per model update: a per-type scan here costs a
    // full catalog walk for each model type no model serves.
    let present = state.manager().served_model_types();
    let wanted = present.as_endpoint_types();
    let current = served.as_endpoint_types();
    for endpoint_type in current.iter().filter(|e| !wanted.contains(e)) {
        enable_endpoint_for_state(state, *endpoint_type, false)?;
    }
    for endpoint_type in wanted.iter().filter(|e| !current.contains(e)) {
        enable_endpoint_for_state(state, *endpoint_type, true)?;
    }
    *served = present;
    Ok(())
}

/// Resolve the legacy backend switches. Readiness ([`generate_engine_capabilities`])
/// and routing both call this with the same `enable_engine_apis`, so they use the
/// same formats.
fn configured_generate_routes(
    enable_engine_apis: bool,
) -> Result<Vec<(String, dynamo_generate_format::SharedFormat)>> {
    use dynamo_generate_format::{named, selected};
    resolve_generate_routes(
        [
            (
                (enable_engine_apis || env_is_truthy(VLLM_ENABLE_INFERENCE_V1_GENERATE_ENV))
                    .then(|| named("vllm")),
                HTTP_SVC_VLLM_GENERATE_PATH_ENV,
                "/inference/v1/generate",
            ),
            (
                (enable_engine_apis || env_is_truthy(SGLANG_ENABLE_GENERATE_ENV)).then(selected),
                HTTP_SVC_SGLANG_GENERATE_PATH_ENV,
                "/generate",
            ),
        ]
        .into_iter()
        .filter_map(|(format, path_env, default_path)| {
            format.map(|format| {
                (
                    format,
                    var(path_env).unwrap_or_else(|_| default_path.to_string()),
                )
            })
        }),
    )
}

fn resolve_generate_routes(
    entries: impl IntoIterator<Item = (Result<dynamo_generate_format::SharedFormat>, String)>,
) -> Result<Vec<(String, dynamo_generate_format::SharedFormat)>> {
    let mut routes = Vec::new();
    for (format, path) in entries {
        validate_generate_route_path(&path)?;
        anyhow::ensure!(
            !routes.iter().any(|(existing, _)| existing == &path),
            "duplicate Generate route path: {path}"
        );
        routes.push((path, format?));
    }
    Ok(routes)
}

fn validate_generate_route_path(path: &str) -> Result<()> {
    if !path.starts_with("/") {
        anyhow::bail!("Generate route path must start with '/': {path:?}");
    }
    if path
        .split('/')
        .any(|segment| segment.starts_with([':', '*']))
    {
        anyhow::bail!("Generate route path segment must not start with ':' or '*': {path:?}");
    }
    Ok(())
}

/// Append route metadata, rejecting duplicate method/path pairs regardless of schema kind.
/// Earlier entries remain appended if a later duplicate returns an error.
fn append_route_docs(
    all_docs: &mut Vec<RouteDoc>,
    seen_routes: &mut HashSet<(axum::http::Method, String)>,
    route_docs: Vec<RouteDoc>,
) -> Result<()> {
    for route_doc in route_docs {
        if !seen_routes.insert((route_doc.method().clone(), route_doc.path().to_owned())) {
            anyhow::bail!("duplicate HTTP route registered: {route_doc}");
        }
        all_docs.push(route_doc);
    }
    Ok(())
}

struct BuiltHttpTransport {
    state: Arc<State>,
    router: axum::Router,
    all_docs: Vec<RouteDoc>,
    seen_route_docs: HashSet<(axum::http::Method, String)>,
}

impl HttpServiceConfigBuilder {
    pub(crate) fn kserve_model_readiness(mut self, template: Option<RequestTemplate>) -> Self {
        self.model_readiness_policy = Some(ModelReadinessPolicy::Kserve(template));
        self
    }

    pub fn add_frontend_route_extension<F>(mut self, extension: F) -> Self
    where
        F: Fn(FrontendExtensionContext) -> anyhow::Result<FrontendRouteSet> + Send + Sync + 'static,
    {
        self.frontend_route_extensions
            .get_or_insert_with(Vec::new)
            .push(Arc::new(extension));
        self
    }

    pub fn add_frontend_route_extension_arc(mut self, extension: FrontendRouteExtension) -> Self {
        self.frontend_route_extensions
            .get_or_insert_with(Vec::new)
            .push(extension);
        self
    }

    /// Build a lean HTTP transport backed by a frontend host.
    ///
    /// The host owns TLS, metrics registration, the model catalog, admin and RL
    /// listeners, frontend load publishing, and two-phase graceful drain. The
    /// builder's settings for those are not read here: the TLS paths, the metrics
    /// config, route extensions, discovery, the cancel token, the runtime and its
    /// metrics and discovery, the namespace, and the RL and admin settings. Set
    /// them on the host.
    pub(crate) fn build_hosted(
        self,
        frontend: Arc<FrontendHandle>,
        tls: Option<TlsAcceptor>,
        system_routes: SystemRoutes,
    ) -> Result<HostedHttpService, anyhow::Error> {
        let config: HttpServiceConfig = self.build_internal()?;
        let built = Self::build_transport(&config, &frontend, system_routes)?;
        Ok(HostedHttpService {
            state: built.state,
            router: built.router,
            port: config.port,
            host: config.host,
            tls,
            route_docs: built.all_docs,
        })
    }

    pub fn build(self) -> Result<HttpService, anyhow::Error> {
        let config: HttpServiceConfig = self.build_internal()?;
        let core = FrontendCore::new(FrontendCoreConfig {
            metrics_prefix: config.metrics_config.prefix(),
            cancel_token: config.cancel_token.clone(),
            discovery: config.discovery.clone(),
            runtime_metrics: config.drt_metrics.clone(),
            router_id: config
                .drt_discovery
                .as_ref()
                .map(|discovery| discovery.instance_id()),
        })?;
        let frontend = core.handle().clone();
        let system_routes = frontend.build_system_routes(&config.frontend_route_extensions)?;
        let mut built = Self::build_transport(&config, &frontend, system_routes)?;

        // Admin routes are served on their own listener, so they are documented after the
        // inference port's `/openapi.json` is built: `route_docs()` lists them, that spec does not.
        // TODO: Add authentication to the admin listener.
        let admin_api_enabled = config.enable_admin_api || admin_api_enabled_from_env();
        let admin = if admin_api_enabled {
            let mut admin_router = axum::Router::new();
            for (route_docs, route) in frontend.admin_routes() {
                append_route_docs(&mut built.all_docs, &mut built.seen_route_docs, route_docs)?;
                admin_router = admin_router.merge(route);
            }
            Some(AdminListener {
                router: system_trace_layer(admin_router),
                addr: listen_socket_addr(&config.admin_host, config.admin_port)?,
            })
        } else {
            None
        };

        let enable_rl_router = config.enable_rl || env_is_truthy("DYN_ENABLE_RL");
        let rl_router = if enable_rl_router {
            let Some(drt) = config.runtime.as_ref() else {
                return Err(anyhow::anyhow!(
                    "RL worker discovery was requested (DYN_ENABLE_RL=true \
                     or enable_rl) but HttpServiceConfig.runtime is not set."
                ));
            };
            let router = rl_routes(drt)?;
            tracing::info!(
                rl_port = config.rl_port,
                "RL worker discovery enabled at /v1/rl/workers"
            );
            Some(router)
        } else {
            None
        };

        // Attach only once nothing above can fail, so a failed build leaves no
        // registry behind on the DRT.
        frontend.attach_to_runtime_metrics();

        Ok(HttpService {
            state: built.state,
            router: built.router,
            port: config.port,
            host: config.host,
            enable_tls: config.enable_tls,
            tls_cert_path: config.tls_cert_path,
            tls_key_path: config.tls_key_path,
            tls_client_ca_cert_path: config.tls_client_ca_cert_path,
            route_docs: built.all_docs,
            rl_router,
            rl_port: config.rl_port,
            shutdown_token: config.shutdown_token,
            force_shutdown_token: config.force_shutdown_token,
            propagation_delay: config.propagation_delay,
            admin,
            frontend_load_target: config.runtime.map(|runtime| FrontendLoadTarget {
                runtime,
                namespace: crate::frontend_input::frontend_load::frontend_load_namespace(
                    config.namespace,
                ),
            }),
            frontend,
        })
    }

    fn build_transport(
        config: &HttpServiceConfig,
        frontend: &FrontendHandle,
        embedded_system: SystemRoutes,
    ) -> Result<BuiltHttpTransport, anyhow::Error> {
        super::image_edits::validate_config()?;
        LazyLock::force(&DISABLE_OPENAI_STRICT_SCHEMA_VALIDATION);
        let runtime_lora_config = RuntimeLoraConfig::from_env()
            .map_err(|error| anyhow::anyhow!("Runtime LoRA configuration is invalid: {error}"))?;
        warn_runtime_lora_inactivity_timeout(runtime_lora_config.enabled);
        let frontend_api_config = config.frontend_api_config.clone();
        let anthropic_endpoints_enabled = config.enable_anthropic_endpoints;
        let systemone_enabled = frontend_api_config.systemone_enabled();
        let generate_routes = configured_generate_routes(config.enable_engine_apis)?;
        // nvext is on by default; an env-truthy DISABLE var turns it off. The
        // builder flag can also force it off (e.g. tests), and wins.
        let nvext_enabled =
            config.enable_nvext && !env_is_truthy(env_llm::DYN_DISABLE_FRONTEND_NVEXT);
        let state = Arc::new(State::from_frontend(
            frontend,
            StateConfig {
                model_readiness_policy: config.model_readiness_policy.clone(),
                runtime_lora_config,
                frontend_api_config,
                responses_api_enabled: config.enable_responses_endpoints,
                anthropic_api_enabled: anthropic_endpoints_enabled,
                generate_capabilities: generate_routes
                    .iter()
                    .map(|(_, format)| format.capability())
                    .collect(),
                nvext_enabled,
                sse_keep_alive: config.sse_keep_alive,
                streaming_backend_error_check: config.streaming_backend_error_check,
                migration_limit: config.migration_limit,
            },
        ));
        state
            .flags
            .set(&EndpointType::Chat, config.enable_chat_endpoints);
        state
            .flags
            .set(&EndpointType::Completion, config.enable_cmpl_endpoints);
        state
            .flags
            .set(&EndpointType::Embedding, config.enable_embeddings_endpoints);
        state
            .flags
            .set(&EndpointType::Responses, config.enable_responses_endpoints);
        state.flags.set(
            &EndpointType::Batch,
            config.enable_batch_endpoints || config.batch_gateway_url.is_some(),
        );
        state.flags.set(
            &EndpointType::AnthropicMessages,
            anthropic_endpoints_enabled,
        );
        state
            .flags
            .set(&EndpointType::Generate, !generate_routes.is_empty());
        state.flags.set(&EndpointType::SystemOne, systemone_enabled);

        let mut all_docs = Vec::new();
        let mut seen_route_docs = HashSet::new();

        // System routes (health, metrics, route extensions, models) — debug-level spans
        let mut system_routes = vec![
            (embedded_system.docs, {
                let state = state.clone();
                embedded_system
                    .router
                    .with_state(Arc::new(move || state.has_any_serving_ready_model()))
            }),
            if anthropic_endpoints_enabled {
                super::anthropic::anthropic_models_router(
                    state.clone(),
                    var(HTTP_SVC_MODELS_PATH_ENV).ok(),
                )
            } else {
                super::openai::list_models_router(state.clone(), var(HTTP_SVC_MODELS_PATH_ENV).ok())
            },
        ];
        if let Some(gateway) = config.batch_gateway_url.as_deref() {
            system_routes.push(super::batch_proxy::router(
                gateway,
                var(HTTP_SVC_FILES_PATH_ENV).ok(),
                var(HTTP_SVC_BATCHES_PATH_ENV).ok(),
                dynamo_http_server::request::get_body_limit(),
                super::batch_proxy::upload_body_limit(),
                state.cancel_token().clone(),
            )?);
        }
        let mut system_router = axum::Router::new();
        for (route_docs, route) in system_routes {
            append_route_docs(&mut all_docs, &mut seen_route_docs, route_docs)?;
            system_router = system_router.merge(route);
        }

        // Inference routes (completions, chat, embeddings, etc.) — info-level spans
        let endpoint_routes = HttpServiceConfigBuilder::get_endpoints_router(
            state.clone(),
            &config.request_template,
            anthropic_endpoints_enabled,
            generate_routes,
            systemone_enabled,
            config.enable_batch_endpoints && config.batch_gateway_url.is_none(),
        )?;
        // Route docs carry the resolved paths, including custom Anthropic bases.
        let mounted_protocols = endpoint_routes
            .iter()
            .flat_map(|(endpoint, docs, _)| docs.iter().map(move |doc| (*endpoint, doc)))
            .filter_map(|(endpoint, doc)| {
                let protocol = match endpoint {
                    EndpointType::SystemOne if doc.path() == super::systemone::DECISIONS_PATH => {
                        MountedProtocol::Decision(dynamo_decisions::Dialect::OpenAi)
                    }
                    EndpointType::SystemOne => {
                        MountedProtocol::Decision(dynamo_decisions::Dialect::Jev)
                    }
                    EndpointType::AnthropicMessages => MountedProtocol::Anthropic,
                    _ => return None,
                };
                Some((doc.path().to_owned(), protocol))
            })
            .collect();
        let mounted_protocols = Arc::new(MountedProtocols(mounted_protocols));
        let mut inference_router = axum::Router::new();
        for (_, route_docs, route) in endpoint_routes {
            append_route_docs(&mut all_docs, &mut seen_route_docs, route_docs)?;
            inference_router = inference_router.merge(route);
        }
        inference_router = inference_router
            .layer(RequestDecompressionLayer::new().pass_through_unaccepted(true))
            .layer(axum::middleware::from_fn_with_state(
                Arc::new(ZstdLimitState {
                    limit: dynamo_http_server::request::get_body_limit(),
                    mounted_protocols: mounted_protocols.clone(),
                }),
                limit_zstd_request_body,
            ));
        inference_router = inference_router.layer(
            TraceLayer::new_for_http()
                .make_span_with(make_inference_request_span)
                .on_response(log_http_response),
        );
        inference_router = inference_router.layer(axum::middleware::from_fn_with_state(
            Arc::new(InferenceReadinessState {
                state: state.clone(),
                mounted_protocols,
            }),
            track_inflight_inference,
        ));

        // OpenAPI documentation routes (system)
        let (openapi_docs, openapi_route) = super::openapi_docs::openapi_router(
            all_docs.clone(),
            super::openapi_docs::OpenApiOptions {
                reasoning_field: state.reasoning_field(),
                streaming_tool_dispatch: state.streaming_tool_dispatch_enabled(),
                streaming_reasoning_dispatch: state.streaming_reasoning_dispatch_enabled(),
            },
        );
        append_route_docs(&mut all_docs, &mut seen_route_docs, openapi_docs)?;
        system_router = system_router.merge(openapi_route);
        system_router = system_trace_layer(system_router);

        let router = system_router.merge(inference_router);

        // Return protocol-compatible JSON errors for unmatched routes. Register this router
        // outside `track_inflight_inference` so unmatched requests do not acquire an
        // inference permit or return `503` while the service is draining.
        let unmatched_router = axum::Router::new()
            .fallback(unmatched_route_fallback)
            .with_state(UnmatchedRouteState {
                anthropic_path: anthropic_endpoints_enabled.then(|| {
                    var(HTTP_SVC_ANTHROPIC_PATH_ENV)
                        .unwrap_or_else(|_| super::anthropic::DEFAULT_MESSAGES_PATH.to_string())
                        .into()
                }),
            })
            .layer(
                // Use the inference span maker so 404s retain method, URI, and request ID
                // at the default log level.
                TraceLayer::new_for_http()
                    .make_span_with(make_inference_request_span)
                    .on_response(log_http_response),
            );
        let router = router.fallback_service(unmatched_router);

        // Echo x-request-id from request to response headers for client correlation
        let router = router.layer(axum::middleware::from_fn(echo_request_id_header));

        Ok(BuiltHttpTransport {
            state,
            router,
            all_docs,
            seen_route_docs,
        })
    }

    pub fn with_request_template(mut self, request_template: Option<RequestTemplate>) -> Self {
        self.request_template = Some(request_template);
        self
    }

    pub fn metrics_prefix(mut self, prefix: Option<String>) -> Self {
        self.metrics_config = Some(MetricsConfig::new(prefix));
        self
    }

    pub fn strip_anthropic_preamble(mut self, enabled: bool) -> Self {
        self.frontend_api_config
            .get_or_insert_with(FrontendApiConfig::default)
            .anthropic_mut()
            .set_strip_preamble(enabled);
        self
    }

    pub fn enable_streaming_tool_dispatch(mut self, enabled: bool) -> Self {
        self.frontend_api_config
            .get_or_insert_with(FrontendApiConfig::default)
            .streaming_dispatch_mut()
            .set_tool_dispatch(enabled);
        self
    }

    pub fn enable_streaming_reasoning_dispatch(mut self, enabled: bool) -> Self {
        self.frontend_api_config
            .get_or_insert_with(FrontendApiConfig::default)
            .streaming_dispatch_mut()
            .set_reasoning_dispatch(enabled);
        self
    }

    pub fn reasoning_field(mut self, reasoning_field: ReasoningField) -> Self {
        self.frontend_api_config
            .get_or_insert_with(FrontendApiConfig::default)
            .set_reasoning_field(reasoning_field);
        self
    }

    pub fn media_rejection(mut self, media_rejection: MediaRejectionConfig) -> Self {
        self.frontend_api_config
            .get_or_insert_with(FrontendApiConfig::default)
            .set_media_rejection(media_rejection);
        self
    }

    fn get_endpoints_router(
        state: Arc<State>,
        request_template: &Option<RequestTemplate>,
        enable_anthropic_endpoints: bool,
        generate_routes: Vec<(String, dynamo_generate_format::SharedFormat)>,
        systemone_enabled: bool,
        enable_batch_endpoints: bool,
    ) -> Result<Vec<(EndpointType, Vec<RouteDoc>, axum::Router)>> {
        let mut routes = Vec::new();
        // Add chat completions route with conditional middleware
        let (chat_docs, chat_route) = super::openai::chat_completions_router(
            state.clone(),
            request_template.clone(),
            var(HTTP_SVC_CHAT_PATH_ENV).ok(),
        );
        let (cmpl_docs, cmpl_route) =
            super::openai::completions_router(state.clone(), var(HTTP_SVC_CMP_PATH_ENV).ok());
        let (embed_docs, embed_route) =
            super::openai::embeddings_router(state.clone(), var(HTTP_SVC_EMB_PATH_ENV).ok());
        let (classify_docs, classify_route) =
            super::openai::classify_router(state.clone(), var(HTTP_SVC_CLASSIFY_PATH_ENV).ok());
        let (rerank_docs, rerank_route) =
            super::openai::rerank_router(state.clone(), var(HTTP_SVC_RERANK_PATH_ENV).ok());
        let (pooling_docs, pooling_route) =
            super::openai::pooling_router(state.clone(), var(HTTP_SVC_POOLING_PATH_ENV).ok());
        let (images_docs, images_route) = super::openai::images_router(state.clone(), None);
        let (videos_docs, videos_route) = super::openai::videos_router(state.clone(), None);
        let (audios_docs, audios_route) = super::openai::audios_router(state.clone(), None);
        let (transcriptions_docs, transcriptions_route) =
            super::transcriptions::transcriptions_router(state.clone(), None);
        let (realtime_docs, realtime_route) = super::realtime::realtime_router(state.clone(), None);
        let (actions_docs, actions_route) = super::openpi::robot_openpi_router(state.clone());
        let (responses_docs, responses_route) = super::openai::responses_router(
            state.clone(),
            request_template.clone(),
            var(HTTP_SVC_RESPONSES_PATH_ENV).ok(),
        );
        let mut endpoint_routes = HashMap::new();
        endpoint_routes.insert(EndpointType::Chat, (chat_docs, chat_route));
        endpoint_routes.insert(EndpointType::Completion, (cmpl_docs, cmpl_route));
        endpoint_routes.insert(EndpointType::Embedding, (embed_docs, embed_route));
        endpoint_routes.insert(EndpointType::Classify, (classify_docs, classify_route));
        endpoint_routes.insert(EndpointType::Rerank, (rerank_docs, rerank_route));
        endpoint_routes.insert(EndpointType::Pooling, (pooling_docs, pooling_route));
        endpoint_routes.insert(EndpointType::Images, (images_docs, images_route));
        endpoint_routes.insert(EndpointType::Videos, (videos_docs, videos_route));
        endpoint_routes.insert(EndpointType::Audios, (audios_docs, audios_route));
        endpoint_routes.insert(
            EndpointType::Transcriptions,
            (transcriptions_docs, transcriptions_route),
        );
        endpoint_routes.insert(EndpointType::Actions, (actions_docs, actions_route));
        endpoint_routes.insert(EndpointType::Realtime, (realtime_docs, realtime_route));
        endpoint_routes.insert(EndpointType::Responses, (responses_docs, responses_route));

        if enable_batch_endpoints {
            let (batch_docs, batch_route) = super::openai::batch_router(
                state.clone(),
                var(HTTP_SVC_FILES_PATH_ENV).ok(),
                var(HTTP_SVC_BATCHES_PATH_ENV).ok(),
            );
            endpoint_routes.insert(EndpointType::Batch, (batch_docs, batch_route));
        }

        if enable_anthropic_endpoints {
            let (anthropic_docs, anthropic_route) = super::anthropic::anthropic_messages_router(
                state.clone(),
                request_template.clone(),
                var(HTTP_SVC_ANTHROPIC_PATH_ENV).ok(),
            );
            endpoint_routes.insert(
                EndpointType::AnthropicMessages,
                (anthropic_docs, anthropic_route),
            );
        }

        if systemone_enabled {
            tracing::warn!("The Decisions and System One APIs are experimental.");
            let path = var(HTTP_SVC_SYSTEMONE_PATH_ENV).ok();
            if let Some(path) = path.as_deref() {
                validate_generate_route_path(path)?;
                anyhow::ensure!(
                    path != super::systemone::DECISIONS_PATH,
                    "System One route must not collide with /v1/decisions"
                );
            }
            let (docs, route) = super::systemone::router(state.clone(), path);
            endpoint_routes.insert(EndpointType::SystemOne, (docs, route));
        }

        if !generate_routes.is_empty() {
            tracing::warn!("The engine-native Generate APIs are experimental.");
            let mut generate_docs = Vec::new();
            let mut generate_route = axum::Router::new();
            for (path, format) in generate_routes {
                let (docs, route) =
                    super::format_generate::router(state.clone(), Some(path), format.clone());
                let route =
                    with_endpoint_gate(route, state.clone(), EndpointType::Generate, Some(format));
                generate_docs.extend(docs);
                generate_route = generate_route.merge(route);
            }
            endpoint_routes.insert(EndpointType::Generate, (generate_docs, generate_route));
        }

        for endpoint_type in EndpointType::all() {
            let Some((docs, route)) = endpoint_routes.remove(&endpoint_type) else {
                tracing::debug!("{} endpoints are disabled", endpoint_type.as_str());
                continue;
            };
            let route = if endpoint_type == EndpointType::Generate {
                // Each Generate route already has its format-specific gate.
                route
            } else {
                with_endpoint_gate(route, state.clone(), endpoint_type, None)
            };
            routes.push((endpoint_type, docs, route));
        }
        Ok(routes)
    }
}

#[cfg(test)]
mod tests {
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
        let mut server_params =
            rcgen::CertificateParams::new(vec!["127.0.0.1".to_string()]).unwrap();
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

        let root = reqwest::Certificate::from_pem(&std::fs::read(certificates.ca.path()).unwrap())
            .unwrap();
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
            .identity(
                reqwest::Identity::from_pem(&untrusted_certificates.client_identity_pem).unwrap(),
            )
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
            dynamo_runtime::pipeline::ManyOut<
                dynamo_runtime::protocols::annotated::Annotated<Resp>,
            >,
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
            dynamo_runtime::pipeline::ManyOut<
                dynamo_runtime::protocols::annotated::Annotated<Resp>,
            >,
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
                let router =
                    super::super::openai::chat_completions_router(state.clone(), None, None)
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
                        assert!(state.manager().add_worker_set(
                            registered_model,
                            "workers",
                            workers
                        ));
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
                            _configs
                                .send_replace(HashMap::from([(1, card.runtime_config.clone())]));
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
        ) -> Result<dynamo_runtime::pipeline::ManyOut<Resp>, dynamo_runtime::pipeline::Error>
        {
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
        let mut incomplete =
            dynamo_discovery::WorkerSet::new("disagg".into(), "decode".into(), card);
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

    #[test]
    fn propagation_delay_defaults_to_five_seconds_and_accepts_zero() {
        let name = env_llm::DYN_FRONTEND_PROPAGATION_DELAY_SECS;
        for (value, seconds) in [(None, 5), (Some("0"), 0), (Some("12"), 12), (Some("-1"), 5)] {
            temp_env::with_var(name, value, || {
                assert_eq!(propagation_delay_from_env(), Duration::from_secs(seconds));
            });
        }
    }

    #[test]
    fn test_propagating_fails_readiness_but_keeps_inference_admission_open() {
        let observer = ServiceObserver::default();
        assert!(observer.is_ready());
        assert!(observer.accepts_inference());

        observer.start_propagating();
        observer.start_propagating();
        assert_eq!(observer.stage(), ServiceStage::Propagating);
        assert!(!observer.is_ready());
        assert!(observer.accepts_inference());

        observer.start_draining();
        observer.start_propagating();
        assert_eq!(observer.stage(), ServiceStage::Draining);
        assert!(!observer.is_ready());
        assert!(!observer.accepts_inference());

        observer.start_stopping();
        observer.start_draining();
        assert_eq!(observer.stage(), ServiceStage::Stopping);
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn runtime_shutdown_serves_inference_during_propagation() {
        let runtime = DistributedRuntime::new(
            dynamo_runtime::Runtime::from_current().unwrap(),
            dynamo_runtime::distributed::DistributedConfig::process_local(),
        )
        .await
        .unwrap();
        let primary = runtime.primary_token();
        let service = temp_env::with_var(
            env_llm::DYN_FRONTEND_PROPAGATION_DELAY_SECS,
            Some("30"),
            || {
                HttpService::builder()
                    .cancel_token(Some(primary.clone()))
                    .build()
                    .unwrap()
                    .with_runtime_shutdown(&runtime)
            },
        );
        service
            .model_manager()
            .add_chat_completions_model("echo", "echo", make_chat_engine())
            .unwrap();
        service
            .enable_model_endpoint(EndpointType::Chat, true)
            .unwrap();
        let state = service.state_clone();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let guard = runtime.register_graceful_task();
        let stop = primary.child_token();
        let server = tokio::spawn(async move {
            let _guard = guard;
            service.run_with_listener(stop, listener).await.unwrap();
        });

        runtime.shutdown();
        wait_for_service_stage(&state, ServiceStage::Propagating).await;
        assert!(!primary.is_cancelled());
        let client = reqwest::Client::new();
        let health = client
            .get(format!("http://{addr}/health"))
            .send()
            .await
            .unwrap();
        assert_eq!(health.status(), reqwest::StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            health.json::<serde_json::Value>().await.unwrap()["stage"],
            "propagating"
        );
        assert_eq!(
            get_status(addr.port(), "/live").await,
            reqwest::StatusCode::OK
        );
        let response = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .json(&serde_json::json!({
                "model": "echo",
                "messages": [{"role": "user", "content": "hello"}]
            }))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json::<serde_json::Value>()
            .await
            .unwrap();
        assert!(response["choices"][0]["message"]["content"].is_string());

        runtime.force_shutdown();
        tokio::time::timeout(Duration::from_secs(2), server)
            .await
            .expect("force must interrupt propagation")
            .unwrap();
        assert_eq!(state.service_stage(), ServiceStage::Stopping);
        tokio::time::timeout(Duration::from_secs(2), primary.cancelled())
            .await
            .unwrap();
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn test_propagation_window_expires_before_inflight_drain() {
        temp_env::async_with_vars(
            [(env_llm::DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS, Some("1"))],
            async {
                let runtime_token = CancellationToken::new();
                let shutdown_token = CancellationToken::new();
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                    .await
                    .expect("failed to bind ephemeral port");
                let port = listener.local_addr().unwrap().port();
                let service = HttpService::builder()
                    .port(port)
                    .cancel_token(Some(runtime_token.clone()))
                    .shutdown_token(Some(shutdown_token.clone()))
                    .propagation_delay(Duration::from_millis(100))
                    .build()
                    .unwrap();
                let state = service.state_clone();
                let inflight = state.acquire_inflight();
                let service_runtime_token = runtime_token.clone();
                let handle = tokio::spawn(async move {
                    service
                        .run_with_listener(service_runtime_token, listener)
                        .await
                        .unwrap();
                });

                shutdown_token.cancel();
                wait_for_service_stage(&state, ServiceStage::Propagating).await;

                assert!(!state.is_ready());
                assert!(state.accepts_inference());
                assert!(!runtime_token.is_cancelled());
                wait_for_service_stage(&state, ServiceStage::Draining).await;
                assert!(!state.accepts_inference());
                assert!(!runtime_token.is_cancelled());

                drop(inflight);
                tokio::time::timeout(Duration::from_secs(1), handle)
                    .await
                    .expect("HTTP service did not stop")
                    .unwrap();
                assert!(runtime_token.is_cancelled());
                assert_eq!(state.service_stage(), ServiceStage::Stopping);
            },
        )
        .await;
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn test_force_shutdown_skips_inflight_drain() {
        temp_env::async_with_vars(
            [(env_llm::DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS, Some("30"))],
            async {
                let runtime_token = CancellationToken::new();
                let shutdown_token = CancellationToken::new();
                let force_shutdown_token = CancellationToken::new();
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                    .await
                    .expect("failed to bind ephemeral port");
                let service = HttpService::builder()
                    .cancel_token(Some(runtime_token.clone()))
                    .shutdown_token(Some(shutdown_token.clone()))
                    .force_shutdown_token(force_shutdown_token.clone())
                    .propagation_delay(Duration::ZERO)
                    .build()
                    .unwrap();
                let state = service.state_clone();
                let inflight = state.acquire_inflight();
                let service_runtime_token = runtime_token.clone();
                let handle = tokio::spawn(async move {
                    service
                        .run_with_listener(service_runtime_token, listener)
                        .await
                        .unwrap();
                });

                shutdown_token.cancel();
                wait_for_service_stage(&state, ServiceStage::Draining).await;
                force_shutdown_token.cancel();

                tokio::time::timeout(Duration::from_secs(1), handle)
                    .await
                    .expect("force shutdown did not skip inflight draining")
                    .unwrap();
                assert!(runtime_token.is_cancelled());
                assert_eq!(state.service_stage(), ServiceStage::Stopping);
                assert_eq!(state.inflight_count(), 1);
                drop(inflight);
            },
        )
        .await;
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn test_explicit_shutdown_stops_after_drain_timeout() {
        temp_env::async_with_vars(
            [(env_llm::DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS, Some("0"))],
            async {
                let runtime_token = CancellationToken::new();
                let shutdown_token = CancellationToken::new();
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                    .await
                    .expect("failed to bind ephemeral port");
                let service = HttpService::builder()
                    .cancel_token(Some(runtime_token.clone()))
                    .shutdown_token(Some(shutdown_token.clone()))
                    .propagation_delay(Duration::ZERO)
                    .build()
                    .unwrap();
                let state = service.state_clone();
                let inflight = state.acquire_inflight();
                let service_runtime_token = runtime_token.clone();
                let handle = tokio::spawn(async move {
                    service
                        .run_with_listener(service_runtime_token, listener)
                        .await
                        .unwrap();
                });

                shutdown_token.cancel();
                tokio::time::timeout(
                    Duration::from_secs(1),
                    wait_for_service_stage(&state, ServiceStage::Stopping),
                )
                .await
                .expect("frontend did not stop after the drain timeout");

                assert!(runtime_token.is_cancelled());
                assert_eq!(state.inflight_count(), 1);
                drop(inflight);
                tokio::time::timeout(Duration::from_secs(1), handle)
                    .await
                    .expect("HTTP service did not stop")
                    .unwrap();
            },
        )
        .await;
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
                    let upstream_listener =
                        tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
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
                        .tls_cert_path(
                            is_tls.then(|| certificates.server_cert.path().to_path_buf()),
                        )
                        .tls_key_path(is_tls.then(|| certificates.server_key.path().to_path_buf()))
                        .build()
                        .unwrap();
                    let state = service.state_clone();
                    let cancel = CancellationToken::new();
                    let _guard = cancel.clone().drop_guard();
                    let server_cancel = cancel.clone();
                    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                    let addr = listener.local_addr().unwrap();
                    let mut task =
                        tokio_util::task::AbortOnDropHandle::new(tokio::spawn(async move {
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
                        .write_all(
                            b"GET /v1/files/file-1/content HTTP/1.1\r\nHost: localhost\r\n\r\n",
                        )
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
        let openai_body: serde_json::Value =
            openai_response.json().await.expect("body must be JSON");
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

    fn second_test_extension(
        context: FrontendExtensionContext,
    ) -> anyhow::Result<FrontendRouteSet> {
        test_status_extension(context, "/test/frontend-route/two")
    }

    fn duplicate_health_extension(
        context: FrontendExtensionContext,
    ) -> anyhow::Result<FrontendRouteSet> {
        test_status_extension(context, "/health")
    }

    fn duplicate_test_extension(
        context: FrontendExtensionContext,
    ) -> anyhow::Result<FrontendRouteSet> {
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
                        let mut request = axum::http::Request::post(path)
                            .header("content-type", "application/json");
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
}
