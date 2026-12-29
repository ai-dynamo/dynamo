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

async fn track_inflight_inference(
    axum::extract::State(readiness): axum::extract::State<Arc<InferenceReadinessState>>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    let state = &readiness.state;

    // Requests rejected during draining should not extend the drain window.
    if !state.is_ready() {
        return readiness.rejection(&request);
    }

    let permit = state.acquire_inflight();
    // Close the race where shutdown starts after the readiness check but
    // before this request is counted as inflight.
    if !state.is_ready() {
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
            .serve(
                self.state.service_observer(),
                self.state.cancel_token().clone(),
                cancel_token,
            )
            .await?;
        Ok(())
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
mod tests;
