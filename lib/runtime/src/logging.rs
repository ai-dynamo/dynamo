// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo Distributed Logging Module.
//!
//! - Configuration loaded from:
//!   1. Environment variables (highest priority).
//!   2. Optional TOML file pointed to by the `DYN_LOGGING_CONFIG_PATH` environment variable.
//!   3. `/opt/dynamo/etc/logging.toml`.
//!
//! Logging can take two console forms: `READABLE` or `JSONL`. Select one with
//! `DYN_LOGGING_CONSOLE_FORMAT=readable|jsonl`; the default is `READABLE`.
//! `DYN_LOGGING_JSONL=1` remains a legacy fallback when the new setting is unset or blank.
//! Console presentation is independent of OpenTelemetry export.
//!
//! To use local timezone for logging timestamps, set the `DYN_LOG_USE_LOCAL_TZ` environment variable to `1`.
//!
//! Filters can be configured using the `DYN_LOG` environment variable or by setting the `filters`
//! key in the TOML configuration file. Filters are comma-separated key-value pairs where the key
//! is the crate or module name and the value is the log level. The default log level is `info`.
//!
//! Example:
//! ```toml
//! log_level = "error"
//!
//! [log_filters]
//! "test_logging" = "info"
//! "test_logging::api" = "trace"
//! ```

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Once, OnceLock};

use figment::{
    Figment,
    providers::{Format, Serialized, Toml},
};
use serde::{Deserialize, Serialize};
use tracing::level_filters::LevelFilter;
use tracing::{Event, Subscriber};
use tracing_subscriber::EnvFilter;
use tracing_subscriber::filter::Targets;
use tracing_subscriber::fmt::time::FormatTime;
use tracing_subscriber::fmt::{FmtContext, FormatFields};
use tracing_subscriber::fmt::{FormattedFields, format::Writer};
use tracing_subscriber::registry::LookupSpan;
use tracing_subscriber::{filter::Directive, fmt};

use crate::config::{
    ConsoleLogFormat, console_log_format, disable_ansi_logging, env_is_truthy,
    legacy_jsonl_logging_enabled, span_events_enabled,
};
use axum::http;
use axum::http::Request;
use serde_json::Value;
use tracing::Id;
use tracing::Span;
use tracing::field::Field;
use tracing::span;
use tracing_subscriber::Layer;
use tracing_subscriber::Registry;
use tracing_subscriber::field::Visit;
use tracing_subscriber::fmt::format::FmtSpan;
use tracing_subscriber::layer::Context;
use tracing_subscriber::layer::Filter;
use tracing_subscriber::registry::SpanData;
use uuid::Uuid;

use opentelemetry::propagation::{Extractor, Injector, TextMapPropagator};
use opentelemetry::trace::TraceContextExt;
use opentelemetry_appender_tracing::layer::OpenTelemetryTracingBridge;
use opentelemetry_otlp::{WithExportConfig, WithHttpConfig, WithTonicConfig};

use opentelemetry::trace::TracerProvider as _;
use opentelemetry_sdk::logs::SdkLoggerProvider;
use opentelemetry_sdk::trace::Sampler;
use tracing_subscriber::layer::SubscriberExt;

use tracing_opentelemetry::OpenTelemetrySpanExt;
use tracing_subscriber::util::SubscriberInitExt;

use crate::config::environment_names::logging as env_logging;
use crate::otlp::{
    OtlpProtocol, get_service_name, otlp_protocol_from_env, parse_key_value_list,
    resolve_otlp_endpoint, resolve_signal_otlp_protocol,
};
use crate::telemetry::{LIFECYCLE_TARGET, lifecycle_tracing_enabled};

/// Default log level
const DEFAULT_FILTER_LEVEL: &str = "info";

/// Once instance to ensure the logger is only initialized once
static INIT: Once = Once::new();

#[derive(Serialize, Deserialize, Debug)]
struct LoggingConfig {
    log_level: String,
    log_filters: HashMap<String, String>,
}
impl Default for LoggingConfig {
    fn default() -> Self {
        LoggingConfig {
            log_level: DEFAULT_FILTER_LEVEL.to_string(),
            log_filters: HashMap::from([
                ("h2".to_string(), "error".to_string()),
                ("tower".to_string(), "error".to_string()),
                ("hyper_util".to_string(), "error".to_string()),
                ("neli".to_string(), "error".to_string()),
                ("async_nats".to_string(), "error".to_string()),
                ("rustls".to_string(), "error".to_string()),
                ("tokenizers".to_string(), "error".to_string()),
                ("axum".to_string(), "error".to_string()),
                ("tonic".to_string(), "error".to_string()),
                ("hf_hub".to_string(), "error".to_string()),
                ("opentelemetry".to_string(), "error".to_string()),
                ("opentelemetry-otlp".to_string(), "error".to_string()),
                ("opentelemetry_sdk".to_string(), "error".to_string()),
            ]),
        }
    }
}

/// `OTEL_<SIGNAL>_EXPORTER` value that exports the signal over OTLP.
const SIGNAL_EXPORTER_OTLP: &str = "otlp";
/// `OTEL_<SIGNAL>_EXPORTER` value that turns the signal's export off.
const SIGNAL_EXPORTER_NONE: &str = "none";

/// Whether `setup_logging` installed an OTLP span exporter. Set once at init, so
/// per-request gates read the installed state instead of the environment.
static OTLP_TRACES_EXPORT_INSTALLED: AtomicBool = AtomicBool::new(false);

/// Resolve one telemetry signal's OTLP export switch.
///
/// A non-blank `OTEL_<SIGNAL>_EXPORTER` wins: `otlp` enables export and any other
/// value (e.g. `none`) disables it. When it is unset
/// or blank, the legacy `OTEL_EXPORT_ENABLED` switch decides, so deployments that only
/// set that keep exporting both traces and logs.
fn resolve_telemetry_signal_export(signal_exporter: Option<&str>, legacy_enabled: bool) -> bool {
    match signal_exporter
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        Some(value) => value.eq_ignore_ascii_case(SIGNAL_EXPORTER_OTLP),
        None => legacy_enabled,
    }
}

fn telemetry_signal_export_enabled(signal_exporter_env: &str) -> bool {
    resolve_telemetry_signal_export(
        std::env::var(signal_exporter_env).ok().as_deref(),
        env_is_truthy(env_logging::otlp::OTEL_EXPORT_ENABLED),
    )
}

/// Whether spans are exported over OTLP (`OTEL_TRACES_EXPORTER`, falling back to
/// `OTEL_EXPORT_ENABLED`).
pub fn otlp_traces_export_enabled() -> bool {
    telemetry_signal_export_enabled(env_logging::otlp::OTEL_TRACES_EXPORTER)
}

/// Whether log records are exported over OTLP (`OTEL_LOGS_EXPORTER`, falling back to
/// `OTEL_EXPORT_ENABLED`).
pub fn otlp_logs_export_enabled() -> bool {
    telemetry_signal_export_enabled(env_logging::otlp::OTEL_LOGS_EXPORTER)
}

/// Whether traces or logs are exported over OTLP.
pub fn otlp_export_enabled() -> bool {
    otlp_traces_export_enabled() || otlp_logs_export_enabled()
}

/// Whether logging init installed an OTLP span exporter. Unlike
/// [`otlp_traces_export_enabled`], this reads no environment and is `false` when the
/// exporter could not be built or logging is not initialized, so it is cheap enough
/// for per-request checks.
pub fn otlp_traces_export_installed() -> bool {
    OTLP_TRACES_EXPORT_INSTALLED.load(Ordering::Relaxed)
}

fn set_otlp_traces_export_installed(installed: bool) {
    OTLP_TRACES_EXPORT_INSTALLED.store(installed, Ordering::Relaxed);
}

/// Warn once at startup about exporter values Dynamo does not implement, since they
/// silently disable the signal.
fn warn_unsupported_signal_exporter(signal_exporter_env: &str) {
    let Ok(raw) = std::env::var(signal_exporter_env) else {
        return;
    };
    let value = raw.trim();
    if !value.is_empty()
        && !value.eq_ignore_ascii_case(SIGNAL_EXPORTER_OTLP)
        && !value.eq_ignore_ascii_case(SIGNAL_EXPORTER_NONE)
    {
        eprintln!(
            "WARNING: unsupported {signal_exporter_env} '{raw}'; only '{SIGNAL_EXPORTER_OTLP}' and '{SIGNAL_EXPORTER_NONE}' are supported, export disabled"
        );
    }
}

/// Note signals that `OTEL_EXPORT_ENABLED` would export but whose own exporter variable
/// turns them off, so an intentional opt-out is visible in the startup logs.
fn log_signals_disabled_over_legacy_switch() {
    if !env_is_truthy(env_logging::otlp::OTEL_EXPORT_ENABLED) {
        return;
    }
    for signal_exporter_env in [
        env_logging::otlp::OTEL_TRACES_EXPORTER,
        env_logging::otlp::OTEL_LOGS_EXPORTER,
    ] {
        let disabled = std::env::var(signal_exporter_env)
            .is_ok_and(|value| value.trim().eq_ignore_ascii_case(SIGNAL_EXPORTER_NONE));
        if disabled {
            tracing::info!(
                "{signal_exporter_env}={SIGNAL_EXPORTER_NONE} disables this signal's OTLP export although OTEL_EXPORT_ENABLED is set"
            );
        }
    }
}

fn parse_trace_sample_ratio(value: Option<&str>) -> Option<f64> {
    let raw = value?;
    match raw.parse::<f64>() {
        Ok(value) if value.is_finite() && (0.0..=1.0).contains(&value) => Some(value),
        _ => {
            eprintln!(
                "WARNING: invalid OTEL_TRACES_SAMPLE_RATIO '{}'; expected a number between 0.0 and 1.0, keeping default sampler",
                raw
            );
            None
        }
    }
}

fn trace_sample_ratio_from_env() -> Option<f64> {
    parse_trace_sample_ratio(
        std::env::var(env_logging::otlp::OTEL_TRACES_SAMPLE_RATIO)
            .ok()
            .as_deref(),
    )
}

pub(crate) fn otel_runtime_handle() -> std::io::Result<tokio::runtime::Handle> {
    // Keep our own long-lived runtime for the exporter. Using the ambient one
    // (Handle::try_current) pins the exporter to whatever runtime is live at init,
    // since INIT (Once) runs setup once. If that's a #[tokio::test] runtime, export
    // silently dies when it drops.
    static OTEL_RUNTIME: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
    if let Some(rt) = OTEL_RUNTIME.get() {
        return Ok(rt.handle().clone());
    }

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .thread_name("dynamo-otel-export")
        .enable_all()
        .build()?;
    Ok(OTEL_RUNTIME.get_or_init(|| rt).handle().clone())
}

/// gRPC metadata carrying the configured OTLP headers.
///
/// `opentelemetry-otlp` reads `OTEL_EXPORTER_OTLP_HEADERS` only on its HTTP
/// path ("as of now, this is only supported for HTTP requests"), and Dynamo
/// defaults to gRPC -- so without this, an authenticated collector rejects
/// every span and log while the variable looks configured. Signal-specific
/// headers replace the generic set rather than merging, per the exporter spec.
fn otlp_metadata_for(signal_env: &str) -> tonic::metadata::MetadataMap {
    let mut metadata = tonic::metadata::MetadataMap::new();
    let raw = std::env::var(signal_env)
        .or_else(|_| std::env::var(env_logging::otlp::OTEL_EXPORTER_OTLP_HEADERS))
        .unwrap_or_default();

    for (key, value) in parse_key_value_list(&raw) {
        match (
            tonic::metadata::MetadataKey::from_bytes(key.as_bytes()),
            tonic::metadata::MetadataValue::try_from(&value),
        ) {
            (Ok(key), Ok(value)) => {
                metadata.insert(key, value);
            }
            _ => tracing::warn!(header = %key, "skipping unusable OTLP header"),
        }
    }
    metadata
}

#[derive(Debug)]
struct OtlpTlsMaterial {
    ca: Option<(std::path::PathBuf, Vec<u8>)>,
    client_identity: Option<Arc<dynamo_transports::tls_utils::ReloadingCertifiedKey>>,
}

#[derive(Debug, thiserror::Error)]
enum OtlpTlsError {
    #[error("failed to read {path}: {source}")]
    ReadFile {
        path: std::path::PathBuf,
        source: std::io::Error,
    },
    #[error("{certificate_var} and {key_var} must be set together")]
    PartialIdentity {
        certificate_var: &'static str,
        key_var: &'static str,
    },
    #[error("{path}: {reason}")]
    InvalidPem {
        path: std::path::PathBuf,
        reason: &'static str,
    },
    #[error("failed to load OTLP client identity: {0}")]
    ClientIdentity(#[source] anyhow::Error),
    #[error("failed to configure OTLP TLS: {0}")]
    Config(String),
    #[error("failed to build OTLP HTTP client: {0}")]
    HttpClient(#[from] reqwest::Error),
    #[error("failed to spawn OTLP HTTP client builder thread: {0}")]
    HttpThreadSpawn(#[source] std::io::Error),
    #[error("OTLP HTTP client builder thread panicked")]
    HttpThreadPanic,
}

impl From<OtlpTlsError> for opentelemetry_otlp::ExporterBuildError {
    fn from(err: OtlpTlsError) -> Self {
        opentelemetry_otlp::ExporterBuildError::InternalFailure(err.to_string())
    }
}

fn otlp_pem_path(
    signal_var: &'static str,
    generic_var: &'static str,
) -> Option<std::path::PathBuf> {
    let non_empty = |name: &str| {
        std::env::var(name)
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    };
    non_empty(signal_var)
        .or_else(|| non_empty(generic_var))
        .map(std::path::PathBuf::from)
}

fn read_otlp_pem(
    signal_var: &'static str,
    generic_var: &'static str,
) -> Result<Option<(std::path::PathBuf, Vec<u8>)>, OtlpTlsError> {
    let Some(path_buf) = otlp_pem_path(signal_var, generic_var) else {
        return Ok(None);
    };
    let bytes = std::fs::read(&path_buf).map_err(|source| OtlpTlsError::ReadFile {
        path: path_buf.clone(),
        source,
    })?;
    Ok(Some((path_buf, bytes)))
}

fn parse_pem_certs(
    path: &std::path::Path,
    bytes: &[u8],
) -> Result<Vec<rustls::pki_types::CertificateDer<'static>>, OtlpTlsError> {
    let mut reader = bytes;
    let certs = rustls_pemfile::certs(&mut reader)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| OtlpTlsError::InvalidPem {
            path: path.to_path_buf(),
            reason: "invalid certificate PEM",
        })?;
    if certs.is_empty() {
        return Err(OtlpTlsError::InvalidPem {
            path: path.to_path_buf(),
            reason: "no certificates in PEM",
        });
    }
    Ok(certs)
}

fn otlp_tls_material_for(
    signal_ca_var: &'static str,
    signal_cert_var: &'static str,
    signal_key_var: &'static str,
) -> Result<OtlpTlsMaterial, OtlpTlsError> {
    use env_logging::otlp as otlp_env;

    let ca = read_otlp_pem(signal_ca_var, otlp_env::OTEL_EXPORTER_OTLP_CERTIFICATE)?;
    let cert = otlp_pem_path(
        signal_cert_var,
        otlp_env::OTEL_EXPORTER_OTLP_CLIENT_CERTIFICATE,
    );
    let key = otlp_pem_path(signal_key_var, otlp_env::OTEL_EXPORTER_OTLP_CLIENT_KEY);

    if let Some((path, bytes)) = &ca {
        parse_pem_certs(path, bytes)?;
    }

    let client_identity = match (cert, key) {
        (Some(cert_path), Some(key_path)) => Some(Arc::new(
            dynamo_transports::tls_utils::ReloadingCertifiedKey::new(&cert_path, &key_path)
                .map_err(OtlpTlsError::ClientIdentity)?,
        )),
        (None, None) => None,
        _ => {
            return Err(OtlpTlsError::PartialIdentity {
                certificate_var: signal_cert_var,
                key_var: signal_key_var,
            });
        }
    };

    Ok(OtlpTlsMaterial {
        ca,
        client_identity,
    })
}

fn is_https_endpoint(endpoint: &str) -> bool {
    endpoint
        .trim_start()
        .get(..8)
        .is_some_and(|scheme| scheme.eq_ignore_ascii_case("https://"))
}

fn otlp_timeout(signal_timeout_var: &'static str) -> std::time::Duration {
    let timeout_ms = [
        signal_timeout_var,
        env_logging::otlp::OTEL_EXPORTER_OTLP_TIMEOUT,
    ]
    .into_iter()
    .find_map(|name| std::env::var(name).ok()?.parse::<u64>().ok())
    .unwrap_or(10_000);
    std::time::Duration::from_millis(timeout_ms)
}

fn otlp_root_store(
    ca: Option<&(std::path::PathBuf, Vec<u8>)>,
) -> Result<rustls::RootCertStore, OtlpTlsError> {
    let mut roots = rustls::RootCertStore::empty();
    let native = rustls_native_certs::load_native_certs();
    if let Some(error) = native.errors.first() {
        tracing::warn!(
            error = %error,
            error_count = native.errors.len(),
            "some system CA certificates could not be loaded"
        );
    }
    if native.certs.is_empty() {
        roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    } else {
        roots.add_parsable_certificates(native.certs);
        if roots.is_empty() {
            roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        }
    }

    if let Some((path, pem)) = ca {
        for cert in parse_pem_certs(path, pem)? {
            roots.add(cert).map_err(|_| OtlpTlsError::InvalidPem {
                path: path.clone(),
                reason: "invalid CA certificate",
            })?;
        }
    }
    Ok(roots)
}

fn build_otlp_rustls_config(
    material: &OtlpTlsMaterial,
) -> Result<rustls::ClientConfig, OtlpTlsError> {
    let roots = otlp_root_store(material.ca.as_ref())?;
    let builder = rustls::ClientConfig::builder_with_provider(Arc::new(
        rustls::crypto::ring::default_provider(),
    ))
    .with_safe_default_protocol_versions()
    .map_err(|error| OtlpTlsError::Config(error.to_string()))?
    .with_root_certificates(roots);
    Ok(match &material.client_identity {
        Some(identity) => builder.with_client_cert_resolver(identity.clone()),
        None => builder.with_no_client_auth(),
    })
}

fn build_otlp_http_client(
    material: &OtlpTlsMaterial,
    timeout: std::time::Duration,
) -> Result<reqwest::blocking::Client, OtlpTlsError> {
    let tls = build_otlp_rustls_config(material)?;
    let builder = reqwest::blocking::Client::builder()
        .use_preconfigured_tls(tls)
        .timeout(timeout);
    // Building a blocking client starts an internal Tokio runtime; do it on a
    // dedicated std thread so it doesn't panic when we're already inside one.
    let thread = std::thread::Builder::new()
        .name("otlp-http-client-init".to_string())
        .spawn(move || builder.build())
        .map_err(OtlpTlsError::HttpThreadSpawn)?;
    match thread.join() {
        Ok(client) => client.map_err(OtlpTlsError::HttpClient),
        Err(_) => Err(OtlpTlsError::HttpThreadPanic),
    }
}

fn build_otlp_grpc_channel(
    endpoint: &str,
    material: &OtlpTlsMaterial,
    timeout: std::time::Duration,
) -> Result<tonic::transport::Channel, opentelemetry_otlp::ExporterBuildError> {
    use tower::Service as _;

    let https_uri: axum::http::Uri =
        endpoint
            .trim_start()
            .parse()
            .map_err(|error: axum::http::uri::InvalidUri| {
                opentelemetry_otlp::ExporterBuildError::InvalidUri(
                    endpoint.to_owned(),
                    error.to_string(),
                )
            })?;
    let mut connect_parts = https_uri.clone().into_parts();
    connect_parts.scheme = Some(axum::http::uri::Scheme::HTTP);
    let connect_uri = axum::http::Uri::from_parts(connect_parts).map_err(|error| {
        opentelemetry_otlp::ExporterBuildError::InvalidUri(endpoint.to_owned(), error.to_string())
    })?;

    let tls = build_otlp_rustls_config(material)?;
    let connector = hyper_rustls::HttpsConnectorBuilder::new()
        .with_tls_config(tls)
        .https_only()
        .enable_http2()
        .build();
    let connector = tower::service_fn(move |uri: axum::http::Uri| {
        let mut connector = connector.clone();
        async move {
            let mut parts = uri.into_parts();
            parts.scheme = Some(axum::http::uri::Scheme::HTTPS);
            let uri = axum::http::Uri::from_parts(parts)?;
            connector.call(uri).await
        }
    });

    // Tonic wraps custom connectors in its own TLS layer when another workspace
    // feature enables it. Keep that wrapper on the HTTP path; hyper-rustls owns
    // TLS here, while `origin` preserves HTTPS request semantics.
    let endpoint = tonic::transport::Endpoint::from_shared(connect_uri.to_string())
        .map_err(|error| {
            opentelemetry_otlp::ExporterBuildError::InvalidUri(
                endpoint.to_owned(),
                error.to_string(),
            )
        })?
        .origin(https_uri)
        .timeout(timeout)
        .connect_timeout(timeout);
    Ok(endpoint.connect_with_connector_lazy(connector))
}

fn build_span_exporter(
    protocol: OtlpProtocol,
    endpoint: &str,
) -> Result<opentelemetry_otlp::SpanExporter, opentelemetry_otlp::ExporterBuildError> {
    match protocol {
        OtlpProtocol::Grpc => {
            let mut builder = opentelemetry_otlp::SpanExporter::builder()
                .with_tonic()
                .with_endpoint(endpoint)
                .with_metadata(otlp_metadata_for(
                    env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_HEADERS,
                ));
            if is_https_endpoint(endpoint) {
                let material = otlp_tls_material_for(
                    env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_CERTIFICATE,
                    env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_CLIENT_CERTIFICATE,
                    env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_CLIENT_KEY,
                )?;
                let channel = build_otlp_grpc_channel(
                    endpoint,
                    &material,
                    otlp_timeout(env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_TIMEOUT),
                )?;
                builder = builder.with_channel(channel);
            }
            builder.build()
        }
        OtlpProtocol::HttpProtobuf => {
            let mut builder = opentelemetry_otlp::SpanExporter::builder()
                .with_http()
                .with_endpoint(endpoint);
            if is_https_endpoint(endpoint) {
                let material = otlp_tls_material_for(
                    env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_CERTIFICATE,
                    env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_CLIENT_CERTIFICATE,
                    env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_CLIENT_KEY,
                )?;
                let client = build_otlp_http_client(
                    &material,
                    otlp_timeout(env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_TIMEOUT),
                )?;
                builder = builder.with_http_client(client);
            }
            builder.build()
        }
    }
}

fn build_log_exporter(
    protocol: OtlpProtocol,
    endpoint: &str,
) -> Result<opentelemetry_otlp::LogExporter, opentelemetry_otlp::ExporterBuildError> {
    match protocol {
        OtlpProtocol::Grpc => {
            let mut builder = opentelemetry_otlp::LogExporter::builder()
                .with_tonic()
                .with_endpoint(endpoint)
                .with_metadata(otlp_metadata_for(
                    env_logging::otlp::OTEL_EXPORTER_OTLP_LOGS_HEADERS,
                ));
            if is_https_endpoint(endpoint) {
                let material = otlp_tls_material_for(
                    env_logging::otlp::OTEL_EXPORTER_OTLP_LOGS_CERTIFICATE,
                    env_logging::otlp::OTEL_EXPORTER_OTLP_LOGS_CLIENT_CERTIFICATE,
                    env_logging::otlp::OTEL_EXPORTER_OTLP_LOGS_CLIENT_KEY,
                )?;
                let channel = build_otlp_grpc_channel(
                    endpoint,
                    &material,
                    otlp_timeout(env_logging::otlp::OTEL_EXPORTER_OTLP_LOGS_TIMEOUT),
                )?;
                builder = builder.with_channel(channel);
            }
            builder.build()
        }
        OtlpProtocol::HttpProtobuf => {
            let mut builder = opentelemetry_otlp::LogExporter::builder()
                .with_http()
                .with_endpoint(endpoint);
            if is_https_endpoint(endpoint) {
                let material = otlp_tls_material_for(
                    env_logging::otlp::OTEL_EXPORTER_OTLP_LOGS_CERTIFICATE,
                    env_logging::otlp::OTEL_EXPORTER_OTLP_LOGS_CLIENT_CERTIFICATE,
                    env_logging::otlp::OTEL_EXPORTER_OTLP_LOGS_CLIENT_KEY,
                )?;
                let client = build_otlp_http_client(
                    &material,
                    otlp_timeout(env_logging::otlp::OTEL_EXPORTER_OTLP_LOGS_TIMEOUT),
                )?;
                builder = builder.with_http_client(client);
            }
            builder.build()
        }
    }
}

fn span_events_for_logging() -> FmtSpan {
    if span_events_enabled() {
        FmtSpan::CLOSE
    } else {
        FmtSpan::NONE
    }
}

/// Log which OTLP signals are exported and where, or that export is disabled.
fn log_otel_init_status(
    service_name: &str,
    traces_endpoint: Option<(OtlpProtocol, String)>,
    logs_endpoint: Option<(OtlpProtocol, String)>,
    console_format: ConsoleLogFormat,
) {
    let signals = match (&traces_endpoint, &logs_endpoint) {
        (Some(_), Some(_)) => "traces and logs",
        (Some(_), None) => "traces only",
        (None, Some(_)) => "logs only",
        (None, None) => "",
    };
    if !signals.is_empty() {
        let describe = |endpoint: Option<(OtlpProtocol, String)>| match endpoint {
            Some((protocol, endpoint)) => format!("{endpoint} ({})", protocol.as_str()),
            None => "disabled".to_string(),
        };
        tracing::info!(
            traces = %describe(traces_endpoint),
            logs = %describe(logs_endpoint),
            service = %service_name,
            console_format = console_format.as_str(),
            "OpenTelemetry OTLP export enabled ({signals})"
        );
    } else {
        tracing::info!(
            service = %service_name,
            console_format = console_format.as_str(),
            "OpenTelemetry OTLP export disabled, traces local only"
        );
    }
}

/// Validate a given trace ID according to W3C Trace Context specifications.
/// A valid trace ID is a 32-character hexadecimal string (lowercase).
pub fn is_valid_trace_id(trace_id: &str) -> bool {
    trace_id.len() == 32 && trace_id.chars().all(|c| c.is_ascii_hexdigit())
}

/// Validate a given span ID according to W3C Trace Context specifications.
/// A valid span ID is a 16-character hexadecimal string (lowercase).
pub fn is_valid_span_id(span_id: &str) -> bool {
    span_id.len() == 16 && span_id.chars().all(|c| c.is_ascii_hexdigit())
}

pub struct DistributedTraceIdLayer;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistributedTraceContext {
    pub trace_id: String,
    pub span_id: String,
    #[serde(
        default = "default_trace_flags",
        skip_serializing_if = "is_default_trace_flags"
    )]
    pub trace_flags: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tracestate: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub x_request_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
}

/// Pending context data collected in on_new_span, to be finalized in on_enter
#[derive(Debug, Clone)]
struct PendingDistributedTraceContext {
    trace_id: Option<String>,
    span_id: Option<String>,
    parent_id: Option<String>,
    trace_flags: Option<String>,
    tracestate: Option<String>,
    x_request_id: Option<String>,
    request_id: Option<String>,
}

/// Macro to emit a tracing event at a dynamic level with a custom target.
macro_rules! emit_at_level {
    ($level:expr, target: $target:expr, $($arg:tt)*) => {
        // tracing::event! requires a compile-time constant level, so we must match
        // on the runtime level and use a literal Level constant in each arm.
        // See: https://github.com/tokio-rs/tracing/issues/2730
        match $level {
            &tracing::Level::ERROR => tracing::event!(target: $target, tracing::Level::ERROR, $($arg)*),
            &tracing::Level::WARN => tracing::event!(target: $target, tracing::Level::WARN, $($arg)*),
            &tracing::Level::INFO => tracing::event!(target: $target, tracing::Level::INFO, $($arg)*),
            &tracing::Level::DEBUG => tracing::event!(target: $target, tracing::Level::DEBUG, $($arg)*),
            &tracing::Level::TRACE => tracing::event!(target: $target, tracing::Level::TRACE, $($arg)*),
        }
    };
}

impl DistributedTraceContext {
    /// Create a traceparent string from the context
    pub fn create_traceparent(&self) -> String {
        format!(
            "00-{}-{}-{}",
            self.trace_id,
            self.span_id,
            normalize_trace_flags(&self.trace_flags)
        )
    }
}

fn default_trace_flags() -> String {
    "01".to_string()
}

fn is_default_trace_flags(trace_flags: &str) -> bool {
    trace_flags == "01"
}

fn is_valid_trace_flags(trace_flags: &str) -> bool {
    trace_flags.len() == 2 && trace_flags.chars().all(|c| c.is_ascii_hexdigit())
}

fn normalize_trace_flags(trace_flags: &str) -> String {
    if is_valid_trace_flags(trace_flags) {
        trace_flags.to_ascii_lowercase()
    } else {
        default_trace_flags()
    }
}

fn current_otel_trace_flags() -> Option<String> {
    let context = Span::current().context();
    let span = context.span();
    let span_context = span.span_context();
    if !span_context.is_valid() {
        return None;
    }

    Some(
        if span_context.trace_flags().is_sampled() {
            "01"
        } else {
            "00"
        }
        .to_string(),
    )
}

/// Parse a traceparent string into its components
pub fn parse_traceparent(traceparent: &str) -> (Option<String>, Option<String>, Option<String>) {
    let (trace_parent, _) = extract_trace_parent(&TraceparentHeader(traceparent));
    (
        trace_parent.trace_id,
        trace_parent.parent_id,
        trace_parent.trace_flags,
    )
}

#[derive(Debug, Clone, Default)]
pub struct TraceParent {
    pub trace_id: Option<String>,
    pub parent_id: Option<String>,
    pub trace_flags: Option<String>,
    pub tracestate: Option<String>,
    pub x_request_id: Option<String>,
    pub request_id: Option<String>,
}

pub trait GenericHeaders {
    fn get(&self, key: &str) -> Option<&str>;
}

struct TraceparentHeader<'a>(&'a str);

impl GenericHeaders for TraceparentHeader<'_> {
    fn get(&self, key: &str) -> Option<&str> {
        (key == "traceparent").then_some(self.0)
    }
}

impl GenericHeaders for async_nats::HeaderMap {
    fn get(&self, key: &str) -> Option<&str> {
        async_nats::HeaderMap::get(self, key).map(|value| value.as_str())
    }
}

impl GenericHeaders for http::HeaderMap {
    fn get(&self, key: &str) -> Option<&str> {
        http::HeaderMap::get(self, key).and_then(|value| value.to_str().ok())
    }
}

impl GenericHeaders for std::collections::HashMap<String, String> {
    fn get(&self, key: &str) -> Option<&str> {
        std::collections::HashMap::get(self, key).map(String::as_str)
    }
}

struct GenericHeaderExtractor<'a, H> {
    headers: &'a H,
    /// Stands in for the `traceparent` header when set.
    traceparent: Option<String>,
}

impl<H: GenericHeaders> Extractor for GenericHeaderExtractor<'_, H> {
    fn get(&self, key: &str) -> Option<&str> {
        match &self.traceparent {
            Some(traceparent) if key == "traceparent" => Some(traceparent),
            _ => self.headers.get(key),
        }
    }

    fn keys(&self) -> Vec<&str> {
        ["traceparent", "tracestate"]
            .into_iter()
            .filter(|key| self.headers.get(key).is_some())
            .collect()
    }
}

/// Returns a version-00 `traceparent` with trace-flags above `02` reduced to the sampled bit.
///
/// `opentelemetry_sdk` 0.31 rejects such a header, for example `03` (sampled plus the W3C
/// Level 2 random-trace-id flag). W3C says to ignore unknown flags, as 0.32 does itself.
fn mask_trace_flags(traceparent: &str) -> Option<String> {
    let traceparent = traceparent.trim();
    let flags = traceparent.strip_prefix("00-")?.rsplit('-').next()?;
    let bits = u8::from_str_radix(flags, 16).ok()?;
    // Uppercase flags are invalid: leave them for the propagator to reject.
    if bits <= 2 || flags.contains(|c: char| !matches!(c, '0'..='9' | 'a'..='f')) {
        return None;
    }
    let mut masked = traceparent.to_owned();
    let sampled = if bits & 1 == 0 { "00" } else { "01" };
    masked.replace_range(traceparent.len() - flags.len().., sampled);
    Some(masked)
}

fn extract_trace_parent<H: GenericHeaders>(
    headers: &H,
) -> (TraceParent, Option<opentelemetry::Context>) {
    let valid_widths = headers.get("traceparent").is_some_and(|header| {
        let mut fields = header.trim().split('-');
        let version_field = fields.next();
        matches!(
            (version_field, fields.next(), fields.next(), fields.next()),
            (Some(version), Some(trace_id), Some(span_id), Some(flags))
                if version.len() == 2
                    && trace_id.len() == 32
                    && span_id.len() == 16
                    && flags.len() == 2
        ) && (version_field != Some("00") || fields.next().is_none())
    });
    let context = if valid_widths {
        TRACE_PROPAGATOR.extract_with_context(
            &opentelemetry::Context::new(),
            &GenericHeaderExtractor {
                headers,
                traceparent: headers.get("traceparent").and_then(mask_trace_flags),
            },
        )
    } else {
        opentelemetry::Context::new()
    };
    let span = context.span();
    let span_context = span.span_context();
    let (trace_id, parent_id, trace_flags, context) = if span_context.is_valid() {
        (
            Some(span_context.trace_id().to_string()),
            Some(span_context.span_id().to_string()),
            Some(format!("{:02x}", span_context.trace_flags().to_u8())),
            Some(context),
        )
    } else {
        (None, None, None, None)
    };

    // Transport hop only: workers read the frontend's forwarded `request-id`.
    // HTTP ingress spans ignore it so a client cannot choose the internal request id.
    let request_id = headers
        .get("request-id")
        .or_else(|| headers.get("x-dynamo-request-id"))
        .filter(|id| uuid::Uuid::parse_str(id).is_ok())
        .map(str::to_string);

    (
        TraceParent {
            trace_id,
            parent_id,
            trace_flags,
            tracestate: headers.get("tracestate").map(str::to_string),
            x_request_id: headers.get("x-request-id").map(str::to_string),
            request_id,
        },
        context,
    )
}

impl TraceParent {
    pub fn from_headers<H: GenericHeaders>(headers: &H) -> TraceParent {
        extract_trace_parent(headers).0
    }
}

/// Create a span for inference request endpoints (completions, chat, embeddings, etc.).
///
/// Uses `target: "request_span"` which is always allowed through the DYN_LOG filter
/// (via `request_span=trace` directive in `filters()`). This ensures request context
/// (request_id, model, trace_id) is always available on log events.
pub fn make_inference_request_span<B>(req: &Request<B>) -> Span {
    let method = req.method();
    let uri = req.uri();
    let version = format!("{:?}", req.version());
    let (trace_parent, otel_context) = extract_trace_parent(req.headers());

    // Always server-minted and the single source of truth; client `request-id` headers are
    // ignored. Client correlation travels separately as `x_request_id`.
    let request_id = Uuid::new_v4().to_string();

    let span = tracing::info_span!(
            target: "request_span",
        "http-request",
        method = %method,
        uri = %uri,
        version = %version,
        trace_id = trace_parent.trace_id,
        parent_id = trace_parent.parent_id,
        trace_flags = trace_parent.trace_flags,
        x_request_id = trace_parent.x_request_id,
        request_id = %request_id,
        model = tracing::field::Empty,
        "request.outcome" = tracing::field::Empty,
        input_tokens = tracing::field::Empty,
        output_tokens = tracing::field::Empty,
        image_count = tracing::field::Empty,
        video_count = tracing::field::Empty,
        audio_count = tracing::field::Empty,
        ttft_ms = tracing::field::Empty,
        avg_itl_ms = tracing::field::Empty,
        prefill_worker_id = tracing::field::Empty,
        decode_worker_id = tracing::field::Empty,
    );

    if let Some(context) = otel_context {
        let _ = span.set_parent(context);
    }

    remember_span_request_id(&span, request_id);

    span
}

/// The request id minted for an inference request span, kept in the span's registry data
/// so it can be read back even when `DistributedTraceIdLayer` is not installed.
struct SpanRequestId(String);

fn remember_span_request_id(span: &Span, request_id: String) {
    span.with_subscriber(|(id, dispatch)| {
        if let Some(data) = dispatch
            .downcast_ref::<Registry>()
            .and_then(|registry| registry.span_data(id))
        {
            data.extensions_mut().insert(SpanRequestId(request_id));
        }
    });
}

/// The request id minted by [`make_inference_request_span`] for the current span or its
/// nearest ancestor. Unlike [`get_distributed_tracing_context`] this does not depend on
/// `DistributedTraceIdLayer`, which is only installed with OTLP/JSONL logging.
pub fn current_span_request_id() -> Option<String> {
    Span::current()
        .with_subscriber(|(id, dispatch)| {
            let registry = dispatch.downcast_ref::<Registry>()?;
            let span = registry.span(id)?;
            span.scope()
                .find_map(|s| s.extensions().get::<SpanRequestId>().map(|r| r.0.clone()))
        })
        .flatten()
}

/// Capture the worker request span on an offloaded thread after entering the caller's
/// captured span. Entering an ancestor already active on the caller's thread would
/// leave an OTel-only lifecycle span current. Other callers keep their current span.
pub fn current_handle_payload_span() -> Span {
    let current = Span::current();
    current
        .with_subscriber(|(id, dispatch)| {
            let registry = dispatch.downcast_ref::<Registry>()?;
            let request_id = registry
                .span(id)?
                .scope()
                .find_map(|span| (span.metadata().name() == "handle_payload").then(|| span.id()))?;
            Some(tracing::dispatcher::with_default(dispatch, || {
                dispatch.enter(&request_id);
                let request = Span::current();
                dispatch.exit(&request_id);
                request
            }))
        })
        .flatten()
        .unwrap_or(current)
}

/// Create a span for system endpoints (health, metrics, models, engine, loras, etc.).
///
/// Same structure as `make_inference_request_span` but uses `target: "system_span"`
/// which follows normal DYN_LOG filtering (debug level by default). The inference
/// span target `request_span` is always-on via a `request_span=trace` directive;
/// system spans are not, keeping high-frequency polling endpoints quiet.
pub fn make_system_request_span<B>(req: &Request<B>) -> Span {
    let method = req.method();
    let uri = req.uri();
    let version = format!("{:?}", req.version());
    let (trace_parent, otel_context) = extract_trace_parent(req.headers());

    let request_id = Uuid::new_v4().to_string();

    let span = tracing::debug_span!(
        target: "system_span",
        "http-request",
        method = %method,
        uri = %uri,
        version = %version,
        trace_id = trace_parent.trace_id,
        parent_id = trace_parent.parent_id,
        trace_flags = trace_parent.trace_flags,
        x_request_id = trace_parent.x_request_id,
        request_id = %request_id,
        model = tracing::field::Empty,
        input_tokens = tracing::field::Empty,
        output_tokens = tracing::field::Empty,
        image_count = tracing::field::Empty,
        video_count = tracing::field::Empty,
        audio_count = tracing::field::Empty,
        ttft_ms = tracing::field::Empty,
        avg_itl_ms = tracing::field::Empty,
        prefill_worker_id = tracing::field::Empty,
        decode_worker_id = tracing::field::Empty,
    );

    if let Some(context) = otel_context {
        let _ = span.set_parent(context);
    }

    span
}

/// Create a handle_payload span from NATS headers with component context
pub fn make_handle_payload_span(
    headers: &async_nats::HeaderMap,
    component: &str,
    endpoint: &str,
    namespace: &str,
    instance_id: u64,
) -> Span {
    let (trace_parent, otel_context) = extract_trace_parent(headers);
    let trace_id = trace_parent.trace_id.as_ref();
    let parent_span_id = trace_parent.parent_id.as_ref();

    if let (Some(trace_id), Some(parent_id)) = (trace_id, parent_span_id) {
        let span = tracing::info_span!(
            target: "request_span",
            "handle_payload",
            otel.kind = "server",
            trace_id = trace_id.as_str(),
            parent_id = parent_id.as_str(),
            trace_flags = trace_parent.trace_flags,
            x_request_id = trace_parent.x_request_id,
            request_id = trace_parent.request_id,
            tracestate = trace_parent.tracestate,
            component = component,
            endpoint = endpoint,
            namespace = namespace,
            instance_id = instance_id,
        );

        if let Some(context) = otel_context {
            let _ = span.set_parent(context);
        }
        span
    } else {
        tracing::info_span!(
            target: "request_span",
            "handle_payload",
            otel.kind = "server",
            trace_flags = trace_parent.trace_flags,
            x_request_id = trace_parent.x_request_id,
            request_id = trace_parent.request_id,
            tracestate = trace_parent.tracestate,
            component = component,
            endpoint = endpoint,
            namespace = namespace,
            instance_id = instance_id,
        )
    }
}

/// Create a handle_payload span from TCP/HashMap headers with component context
pub fn make_handle_payload_span_from_tcp_headers(
    headers: &std::collections::HashMap<String, String>,
    component: &str,
    endpoint: &str,
    namespace: &str,
    instance_id: u64,
) -> Span {
    let (trace_parent, otel_context) = extract_trace_parent(headers);

    if let (Some(trace_id), Some(parent_id)) = (
        trace_parent.trace_id.as_ref(),
        trace_parent.parent_id.as_ref(),
    ) {
        let span = tracing::info_span!(
            target: "request_span",
            "handle_payload",
            otel.kind = "server",
            trace_id = trace_id.as_str(),
            parent_id = parent_id.as_str(),
            trace_flags = trace_parent.trace_flags,
            x_request_id = trace_parent.x_request_id,
            request_id = trace_parent.request_id,
            tracestate = trace_parent.tracestate,
            component = component,
            endpoint = endpoint,
            namespace = namespace,
            instance_id = instance_id,
        );

        if let Some(context) = otel_context {
            let _ = span.set_parent(context);
        }
        span
    } else {
        tracing::info_span!(
            target: "request_span",
            "handle_payload",
            otel.kind = "server",
            trace_flags = trace_parent.trace_flags,
            x_request_id = trace_parent.x_request_id,
            request_id = trace_parent.request_id,
            tracestate = trace_parent.tracestate,
            component = component,
            endpoint = endpoint,
            namespace = namespace,
            instance_id = instance_id,
        )
    }
}

/// Extract OpenTelemetry trace context from NATS headers for distributed tracing
pub fn extract_otel_context_from_nats_headers(
    headers: &async_nats::HeaderMap,
) -> (
    Option<opentelemetry::Context>,
    Option<String>,
    Option<String>,
) {
    let (trace_parent, context) = extract_trace_parent(headers);
    (context, trace_parent.trace_id, trace_parent.parent_id)
}

/// Inject OpenTelemetry trace context into NATS headers using W3C Trace Context propagation
pub fn inject_otel_context_into_nats_headers(
    headers: &mut async_nats::HeaderMap,
    context: Option<opentelemetry::Context>,
) {
    let otel_context = context.unwrap_or_else(|| Span::current().context());

    struct NatsHeaderInjector<'a>(&'a mut async_nats::HeaderMap);

    impl<'a> Injector for NatsHeaderInjector<'a> {
        fn set(&mut self, key: &str, value: String) {
            self.0.insert(key, value);
        }
    }

    let mut injector = NatsHeaderInjector(headers);
    TRACE_PROPAGATOR.inject_context(&otel_context, &mut injector);
}

/// Inject trace context from current span into NATS headers
pub fn inject_current_trace_into_nats_headers(headers: &mut async_nats::HeaderMap) {
    inject_otel_context_into_nats_headers(headers, None);
}

// Inject trace headers into a generic HashMap for HTTP/TCP transports
pub fn inject_trace_headers_into_map(headers: &mut std::collections::HashMap<String, String>) {
    if let Some(trace_context) = get_distributed_tracing_context() {
        // Inject W3C traceparent header
        headers.insert(
            "traceparent".to_string(),
            trace_context.create_traceparent(),
        );

        // Inject optional tracestate
        if let Some(tracestate) = trace_context.tracestate {
            headers.insert("tracestate".to_string(), tracestate);
        }

        // Inject custom request IDs
        if let Some(x_request_id) = trace_context.x_request_id {
            headers.insert("x-request-id".to_string(), x_request_id);
        }
        if let Some(request_id) = trace_context.request_id {
            headers.insert("request-id".to_string(), request_id);
        }
    }
}

pub fn otel_parent_context_from_distributed(
    ctx: &DistributedTraceContext,
) -> Option<opentelemetry::Context> {
    let mut headers = async_nats::HeaderMap::new();
    headers.insert("traceparent", ctx.create_traceparent());

    if let Some(ref tracestate) = ctx.tracestate {
        headers.insert("tracestate", tracestate.as_str());
    }

    let (otel_context, _trace_id, _parent_span_id) =
        extract_otel_context_from_nats_headers(&headers);
    otel_context
}

/// Create a client_request span linked to the parent trace context
pub fn make_client_request_span(
    operation: &str,
    request_id: &str,
    trace_context: Option<&DistributedTraceContext>,
    instance_id: Option<&str>,
) -> Span {
    if let Some(ctx) = trace_context {
        let otel_context = otel_parent_context_from_distributed(ctx);

        let span = if let Some(inst_id) = instance_id {
            tracing::info_span!(
                "client_request",
                operation = operation,
                request_id = request_id,
                instance_id = inst_id,
                trace_id = ctx.trace_id.as_str(),
                parent_id = ctx.span_id.as_str(),
                trace_flags = ctx.trace_flags.as_str(),
                x_request_id = ctx.x_request_id.as_deref(),
            )
        } else {
            tracing::info_span!(
                "client_request",
                operation = operation,
                request_id = request_id,
                trace_id = ctx.trace_id.as_str(),
                parent_id = ctx.span_id.as_str(),
                trace_flags = ctx.trace_flags.as_str(),
                x_request_id = ctx.x_request_id.as_deref(),
            )
        };

        if let Some(context) = otel_context {
            let _ = span.set_parent(context);
        }

        span
    } else if let Some(inst_id) = instance_id {
        tracing::info_span!(
            "client_request",
            operation = operation,
            request_id = request_id,
            instance_id = inst_id,
        )
    } else {
        tracing::info_span!(
            "client_request",
            operation = operation,
            request_id = request_id,
        )
    }
}

#[derive(Debug, Default)]
pub struct FieldVisitor {
    pub fields: HashMap<String, String>,
}

impl Visit for FieldVisitor {
    fn record_str(&mut self, field: &Field, value: &str) {
        self.fields
            .insert(field.name().to_string(), value.to_string());
    }

    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        self.fields
            .insert(field.name().to_string(), format!("{:?}", value).to_string());
    }
}

impl<S> Layer<S> for DistributedTraceIdLayer
where
    S: Subscriber + for<'a> tracing_subscriber::registry::LookupSpan<'a>,
{
    // Collects span attributes and metadata in on_new_span
    // Final initialization deferred to on_enter when OtelData is available
    fn on_new_span(&self, attrs: &span::Attributes<'_>, id: &Id, ctx: Context<'_, S>) {
        if let Some(span) = ctx.span(id) {
            let mut trace_id: Option<String> = None;
            let mut parent_id: Option<String> = None;
            let mut span_id: Option<String> = None;
            let mut trace_flags: Option<String> = None;
            let mut x_request_id: Option<String> = None;
            let mut request_id: Option<String> = None;
            let mut tracestate: Option<String> = None;
            let mut visitor = FieldVisitor::default();
            attrs.record(&mut visitor);

            // Extract trace_id from span attributes
            if let Some(trace_id_input) = visitor.fields.get("trace_id") {
                if !is_valid_trace_id(trace_id_input) {
                    tracing::trace!("trace id  '{trace_id_input}' is not valid! Ignoring.");
                } else {
                    trace_id = Some(trace_id_input.to_string());
                }
            }

            // Extract span_id from span attributes
            if let Some(span_id_input) = visitor.fields.get("span_id") {
                if !is_valid_span_id(span_id_input) {
                    tracing::trace!("span id  '{span_id_input}' is not valid! Ignoring.");
                } else {
                    span_id = Some(span_id_input.to_string());
                }
            }

            // Extract parent_id from span attributes
            if let Some(parent_id_input) = visitor.fields.get("parent_id") {
                if !is_valid_span_id(parent_id_input) {
                    tracing::trace!("parent id  '{parent_id_input}' is not valid! Ignoring.");
                } else {
                    parent_id = Some(parent_id_input.to_string());
                }
            }

            if let Some(trace_flags_input) = visitor.fields.get("trace_flags") {
                if !is_valid_trace_flags(trace_flags_input) {
                    tracing::trace!("trace flags '{trace_flags_input}' are not valid! Ignoring.");
                } else {
                    trace_flags = Some(trace_flags_input.to_ascii_lowercase());
                }
            }

            // Extract tracestate
            if let Some(tracestate_input) = visitor.fields.get("tracestate") {
                tracestate = Some(tracestate_input.to_string());
            }

            // Extract x_request_id
            if let Some(x_request_id_input) = visitor.fields.get("x_request_id") {
                x_request_id = Some(x_request_id_input.to_string());
            }

            // Extract request_id (with backward compat for x_dynamo_request_id)
            if let Some(request_id_input) = visitor.fields.get("request_id") {
                request_id = Some(request_id_input.to_string());
            } else if let Some(x_request_id_input) = visitor.fields.get("x_dynamo_request_id") {
                request_id = Some(x_request_id_input.to_string());
            }

            // Inherit trace context from parent span if available
            if parent_id.is_none()
                && let Some(parent_span_id) = ctx.current_span().id()
                && let Some(parent_span) = ctx.span(parent_span_id)
            {
                let parent_ext = parent_span.extensions();
                if let Some(parent_tracing_context) = parent_ext.get::<DistributedTraceContext>() {
                    trace_id = Some(parent_tracing_context.trace_id.clone());
                    parent_id = Some(parent_tracing_context.span_id.clone());
                    if trace_flags.is_none() {
                        trace_flags = Some(parent_tracing_context.trace_flags.clone());
                    }
                    tracestate = parent_tracing_context.tracestate.clone();
                    if x_request_id.is_none() {
                        x_request_id = parent_tracing_context.x_request_id.clone();
                    }
                    if request_id.is_none() {
                        request_id = parent_tracing_context.request_id.clone();
                    }
                }
            }

            // Validate consistency
            if (parent_id.is_some() || span_id.is_some()) && trace_id.is_none() {
                tracing::error!("parent id or span id are set but trace id is not set!");
                // Clear inconsistent IDs to maintain trace integrity
                parent_id = None;
                span_id = None;
            }

            // Store pending context - will be finalized in on_enter
            let mut extensions = span.extensions_mut();
            extensions.insert(PendingDistributedTraceContext {
                trace_id,
                span_id,
                parent_id,
                trace_flags,
                tracestate,
                x_request_id,
                request_id,
            });
        }
    }

    // Finalizes the DistributedTraceContext when span is entered
    // At this point, OtelData should have valid trace_id and span_id
    fn on_enter(&self, id: &Id, ctx: Context<'_, S>) {
        if let Some(span) = ctx.span(id) {
            // Check if already initialized (e.g., span re-entered)
            {
                let extensions = span.extensions();
                if extensions.get::<DistributedTraceContext>().is_some() {
                    return;
                }
            }

            // Get the pending context and extract OtelData IDs
            let mut extensions = span.extensions_mut();
            let pending = match extensions.remove::<PendingDistributedTraceContext>() {
                Some(p) => p,
                None => {
                    // This shouldn't happen - on_new_span should have created it
                    tracing::error!("PendingDistributedTraceContext not found in on_enter");
                    return;
                }
            };

            let mut trace_id = pending.trace_id;
            let mut span_id = pending.span_id;
            let parent_id = pending.parent_id;
            let mut trace_flags = pending.trace_flags;
            let tracestate = pending.tracestate;
            let x_request_id = pending.x_request_id;
            let request_id = pending.request_id;

            // Try to extract from OtelData if not already set
            // Need to drop extensions_mut to get immutable borrow for OtelData
            drop(extensions);

            if trace_id.is_none() || span_id.is_none() {
                let extensions = span.extensions();
                if let Some(otel_data) = extensions.get::<tracing_opentelemetry::OtelData>() {
                    // Extract trace_id from OTEL data if not already set
                    if trace_id.is_none()
                        && let Some(otel_trace_id) = otel_data.trace_id()
                    {
                        let trace_id_str = format!("{}", otel_trace_id);
                        if is_valid_trace_id(&trace_id_str) {
                            trace_id = Some(trace_id_str);
                        }
                    }

                    // Extract span_id from OTEL data if not already set
                    if span_id.is_none()
                        && let Some(otel_span_id) = otel_data.span_id()
                    {
                        let span_id_str = format!("{}", otel_span_id);
                        if is_valid_span_id(&span_id_str) {
                            span_id = Some(span_id_str);
                        }
                    }
                }
            }

            if trace_flags.is_none() {
                trace_flags = current_otel_trace_flags();
            }

            // Panic if we still don't have required IDs
            if trace_id.is_none() {
                panic!(
                    "trace_id is not set in on_enter - OtelData may not be properly initialized"
                );
            }

            if span_id.is_none() {
                panic!("span_id is not set in on_enter - OtelData may not be properly initialized");
            }

            let span_level = span.metadata().level();
            let mut extensions = span.extensions_mut();
            extensions.insert(DistributedTraceContext {
                trace_id: trace_id.expect("Trace ID must be set"),
                span_id: span_id.expect("Span ID must be set"),
                trace_flags: trace_flags.unwrap_or_else(default_trace_flags),
                parent_id,
                tracestate,
                x_request_id,
                request_id,
            });

            drop(extensions);

            // Emit SPAN_FIRST_ENTRY event. This only runs if the span passed the layer's filter
            // (on_enter is not called for filtered-out spans), so no additional check needed.
            if span_events_enabled() {
                emit_at_level!(span_level, target: "span_event", message = "SPAN_FIRST_ENTRY");
            }
        }
    }
}

// Enables functions to retreive their current
// context for adding to distributed headers
pub fn get_distributed_tracing_context() -> Option<DistributedTraceContext> {
    Span::current()
        .with_subscriber(|(id, subscriber)| {
            subscriber
                .downcast_ref::<Registry>()
                .and_then(|registry| registry.span_data(id))
                .and_then(|span_data| {
                    let extensions = span_data.extensions();
                    extensions.get::<DistributedTraceContext>().cloned()
                })
        })
        .flatten()
        .map(|mut context| {
            // Propagate this node's live OTel sampling decision (W3C: `sampled`
            // reflects the immediate caller, not the original client), so a
            // non-parent sampler overrides the inbound flag downstream.
            if let Some(trace_flags) = current_otel_trace_flags() {
                context.trace_flags = trace_flags;
            }
            context
        })
}

/// Initialize logging (idempotent). Safe to call with or without a running
/// Tokio runtime — OTLP exporters fall back to a persistent background runtime.
pub fn init() {
    INIT.call_once(|| {
        if let Err(e) = setup_logging() {
            eprintln!("Failed to initialize logging: {}", e);
            std::process::exit(1);
        }
    });
}

/// Filter for the NVTX mirror layer: `Some` only when the `nvtx` feature is compiled in and
/// `DYN_NVTX` is on. It is the console logger's filter, so the mirror sees exactly the spans
/// the rest of the stack creates and never changes a callsite's cached interest.
///
/// This runs before `nvtx::init` (runtime startup), so the layer starts ranges directly
/// instead of consulting the runtime flag: installing it already implies the switch is on.
fn nvtx_layer_filter() -> Option<LoggingFilter> {
    #[cfg(feature = "nvtx")]
    {
        crate::nvtx::switch_from_env().then(|| filters(load_config()))
    }
    #[cfg(not(feature = "nvtx"))]
    {
        None
    }
}

/// Build `registry()` + `$stack` as a [`tracing::Dispatch`], with the NVTX mirror layer
/// underneath when `$nvtx_filter` is `Some`.
///
/// Two separate stacks rather than an `Option` layer: an absent `Option` (or `Identity`)
/// layer answers `register_callsite` with `Interest::always()`, which turns every callsite
/// the per-layer filters reject into `Interest::sometimes()`, so each disabled `debug!` /
/// `trace!` would re-run every filter instead of hitting the callsite cache. `$stack` is
/// expanded once per branch so its generic layers are built for the right subscriber type.
macro_rules! registry_dispatch {
    ($nvtx_filter:expr, |$base:ident| $stack:expr) => {{
        let nvtx_filter: Option<LoggingFilter> = $nvtx_filter;
        #[cfg(feature = "nvtx")]
        let dispatch = match nvtx_filter {
            Some(filter) => {
                let $base =
                    tracing_subscriber::registry().with(crate::nvtx::span_layer::layer(filter));
                tracing::Dispatch::new($stack)
            }
            None => {
                let $base = tracing_subscriber::registry();
                tracing::Dispatch::new($stack)
            }
        };
        #[cfg(not(feature = "nvtx"))]
        let dispatch = {
            debug_assert!(nvtx_filter.is_none());
            let $base = tracing_subscriber::registry();
            tracing::Dispatch::new($stack)
        };
        dispatch
    }};
}

#[cfg(feature = "tokio-console")]
fn setup_logging() -> Result<(), Box<dyn std::error::Error>> {
    let tokio_console_layer = console_subscriber::ConsoleLayer::builder()
        .with_default_env()
        .server_addr(([0, 0, 0, 0], console_subscriber::Server::DEFAULT_PORT))
        .spawn();
    let tokio_console_target = tracing_subscriber::filter::Targets::new()
        .with_default(LevelFilter::ERROR)
        .with_target("runtime", LevelFilter::TRACE)
        .with_target("tokio", LevelFilter::TRACE);
    let format = console_log_format();
    let fmt_filter = filters(load_config());
    registry_dispatch!(nvtx_layer_filter(), |base| base
        .with(console_layer(format, FmtSpan::NONE, fmt_filter))
        .with(tokio_console_layer.with_filter(tokio_console_target)))
    .init();
    Ok(())
}

#[cfg(not(feature = "tokio-console"))]
fn setup_logging() -> Result<(), Box<dyn std::error::Error>> {
    let fmt_filter_layer = filters(load_config());
    let trace_filter_layer = filters(load_config());
    let otel_filter_layer = otel_filters(load_config(), lifecycle_tracing_enabled());
    let otel_logs_filter_layer = filters(load_config());
    let console_format = console_log_format();
    let legacy_jsonl_enabled = legacy_jsonl_logging_enabled();
    warn_unsupported_signal_exporter(env_logging::otlp::OTEL_TRACES_EXPORTER);
    warn_unsupported_signal_exporter(env_logging::otlp::OTEL_LOGS_EXPORTER);
    let mut traces_export = otlp_traces_export_enabled();
    let mut logs_export = otlp_logs_export_enabled();
    let otlp_enabled = traces_export || logs_export;
    // Keep the legacy JSONL switch as a trace-context signal even when the new
    // setting overrides console presentation. Older deployments rely on it for
    // downstream trace propagation without OTLP export.
    let trace_context_enabled =
        otlp_enabled || legacy_jsonl_enabled || console_format == ConsoleLogFormat::Jsonl;
    let span_events = if trace_context_enabled {
        span_events_for_logging()
    } else {
        FmtSpan::NONE
    };

    if trace_context_enabled {
        let service_name = get_service_name();
        let sample_ratio = trace_sample_ratio_from_env();

        // Build tracer and logger providers. Each signal gets an OTLP exporter only when
        // its own switch is on; a tracer without an exporter still mints trace IDs for logs.
        let (tracer_provider, logger_provider_opt, traces_status, logs_status) = if otlp_enabled {
            // Building the OTLP exporters spawns a background flush task, so it needs a
            // live, persistent reactor
            let otel_handle = otel_runtime_handle()?;
            let _otel_reactor_guard = otel_handle.enter();
            let protocol = otlp_protocol_from_env();
            let traces_protocol = resolve_signal_otlp_protocol(
                protocol,
                std::env::var(env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_PROTOCOL)
                    .ok()
                    .as_deref(),
                env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_PROTOCOL,
            );
            let logs_protocol = resolve_signal_otlp_protocol(
                protocol,
                std::env::var(env_logging::otlp::OTEL_EXPORTER_OTLP_LOGS_PROTOCOL)
                    .ok()
                    .as_deref(),
                env_logging::otlp::OTEL_EXPORTER_OTLP_LOGS_PROTOCOL,
            );
            let generic_endpoint =
                std::env::var(env_logging::otlp::OTEL_EXPORTER_OTLP_ENDPOINT).ok();
            let traces_endpoint_env =
                std::env::var(env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_ENDPOINT).ok();
            let logs_endpoint_env =
                std::env::var(env_logging::otlp::OTEL_EXPORTER_OTLP_LOGS_ENDPOINT).ok();
            let traces_endpoint = resolve_otlp_endpoint(
                traces_protocol,
                traces_endpoint_env,
                generic_endpoint.clone(),
                "/v1/traces",
            );
            let logs_endpoint = resolve_otlp_endpoint(
                logs_protocol,
                logs_endpoint_env,
                generic_endpoint,
                "/v1/logs",
            );

            let resource = opentelemetry_sdk::Resource::builder_empty()
                .with_service_name(service_name.clone())
                .build();

            let mut tracer_provider_builder =
                opentelemetry_sdk::trace::SdkTracerProvider::builder()
                    .with_resource(resource.clone());
            // An exporter that can't be built (e.g. an unsupported endpoint inherited from
            // the environment) disables only that signal rather than failing startup.
            if traces_export {
                match build_span_exporter(traces_protocol, &traces_endpoint) {
                    Ok(span_exporter) => {
                        tracer_provider_builder =
                            tracer_provider_builder.with_batch_exporter(span_exporter);
                    }
                    Err(e) => {
                        eprintln!(
                            "WARNING: OTLP trace export to '{traces_endpoint}' disabled: {e}"
                        );
                        traces_export = false;
                    }
                }
            }
            if let Some(sample_ratio) = sample_ratio {
                tracer_provider_builder = tracer_provider_builder.with_sampler(
                    Sampler::ParentBased(Box::new(Sampler::TraceIdRatioBased(sample_ratio))),
                );
            }
            let tracer_provider = tracer_provider_builder.build();

            let logger_provider = if logs_export {
                match build_log_exporter(logs_protocol, &logs_endpoint) {
                    Ok(log_exporter) => Some(
                        SdkLoggerProvider::builder()
                            .with_batch_exporter(log_exporter)
                            .with_resource(resource)
                            .build(),
                    ),
                    Err(e) => {
                        eprintln!("WARNING: OTLP log export to '{logs_endpoint}' disabled: {e}");
                        logs_export = false;
                        None
                    }
                }
            } else {
                None
            };

            (
                tracer_provider,
                logger_provider,
                traces_export.then_some((traces_protocol, traces_endpoint)),
                logs_export.then_some((logs_protocol, logs_endpoint)),
            )
        } else {
            // No export - traces generated locally only (for logging/trace IDs)
            let mut provider_builder = opentelemetry_sdk::trace::SdkTracerProvider::builder()
                .with_resource(
                    opentelemetry_sdk::Resource::builder_empty()
                        .with_service_name(service_name.clone())
                        .build(),
                );
            if let Some(sample_ratio) = sample_ratio {
                provider_builder = provider_builder.with_sampler(Sampler::ParentBased(Box::new(
                    Sampler::TraceIdRatioBased(sample_ratio),
                )));
            }
            let provider = provider_builder.build();

            (provider, None, None, None)
        };

        // Register the provider globally so direct OTel API users
        // (`opentelemetry::global::tracer(...)`) hit the same exporter as
        // the tracing-opentelemetry bridge below. Without this, ad-hoc
        // OTel spans created via `global::tracer()` go to the default
        // no-op provider and are silently dropped.
        // Cheap — `SdkTracerProvider` is Arc-shared internally.
        opentelemetry::global::set_tracer_provider(tracer_provider.clone());

        let tracer = tracer_provider.tracer(service_name.to_string());
        // Filter outside the `Option`: a bare `None` layer registers interest in every
        // callsite, so each disabled `debug!`/`trace!` would run every per-layer filter
        // on every call instead of being skipped at its callsite. Built inside the stack
        // because `Filtered` is generic over the subscriber, which differs per branch.
        registry_dispatch!(nvtx_layer_filter(), |base| base
            .with(
                tracing_opentelemetry::layer()
                    .with_tracer(tracer)
                    .with_filter(otel_filter_layer),
            )
            .with(
                logger_provider_opt
                    .as_ref()
                    .map(OpenTelemetryTracingBridge::new)
                    .with_filter(otel_logs_filter_layer),
            )
            .with(DistributedTraceIdLayer.with_filter(trace_filter_layer))
            .with(console_layer(console_format, span_events, fmt_filter_layer)))
        .init();

        set_otlp_traces_export_installed(traces_status.is_some());
        log_otel_init_status(&service_name, traces_status, logs_status, console_format);
    } else {
        registry_dispatch!(nvtx_layer_filter(), |base| base.with(console_layer(
            console_format,
            span_events,
            fmt_filter_layer
        )))
        .init();
    }
    log_signals_disabled_over_legacy_switch();

    Ok(())
}

/// Console (stderr) fmt layer whose event format is selected by
/// `DYN_LOGGING_CONSOLE_FORMAT`, independent of the OTel export state.
fn console_layer<S>(
    format: ConsoleLogFormat,
    span_events: FmtSpan,
    filter_layer: LoggingFilter,
) -> impl Layer<S>
where
    S: Subscriber + for<'a> LookupSpan<'a> + 'static,
{
    fmt::layer()
        .with_ansi(format == ConsoleLogFormat::Readable && !disable_ansi_logging())
        .with_span_events(span_events)
        .event_format(ConsoleEventFormatter::new(format))
        .with_writer(std::io::stderr)
        .with_filter(filter_layer)
}

type ReadableEventFormatter = tracing_subscriber::fmt::format::Format<
    tracing_subscriber::fmt::format::Compact,
    TimeFormatter,
>;

enum ConsoleEventFormatter {
    Readable(ReadableEventFormatter),
    Jsonl(CustomJsonFormatter),
}

impl ConsoleEventFormatter {
    fn new(format: ConsoleLogFormat) -> Self {
        match format {
            ConsoleLogFormat::Readable => {
                Self::Readable(fmt::format().compact().with_timer(TimeFormatter::new()))
            }
            ConsoleLogFormat::Jsonl => Self::Jsonl(CustomJsonFormatter::new()),
        }
    }
}

impl<S, N> tracing_subscriber::fmt::FormatEvent<S, N> for ConsoleEventFormatter
where
    S: Subscriber + for<'a> LookupSpan<'a>,
    N: for<'a> FormatFields<'a> + 'static,
{
    fn format_event(
        &self,
        ctx: &FmtContext<'_, S, N>,
        writer: Writer<'_>,
        event: &Event<'_>,
    ) -> std::fmt::Result {
        match self {
            Self::Readable(formatter) => {
                tracing_subscriber::fmt::FormatEvent::format_event(formatter, ctx, writer, event)
            }
            Self::Jsonl(formatter) => {
                tracing_subscriber::fmt::FormatEvent::format_event(formatter, ctx, writer, event)
            }
        }
    }
}

#[allow(clippy::large_enum_variant)] // Constructed once during logging initialization.
enum LoggingFilter {
    Targets(Targets),
    Env(EnvFilter),
}

impl<S> Filter<S> for LoggingFilter {
    #[inline]
    fn enabled(&self, meta: &tracing::Metadata<'_>, cx: &Context<'_, S>) -> bool {
        match self {
            Self::Targets(filter) => <Targets as Filter<S>>::enabled(filter, meta, cx),
            Self::Env(filter) => <EnvFilter as Filter<S>>::enabled(filter, meta, cx),
        }
    }

    #[inline]
    fn callsite_enabled(
        &self,
        meta: &'static tracing::Metadata<'static>,
    ) -> tracing::subscriber::Interest {
        match self {
            Self::Targets(filter) => <Targets as Filter<S>>::callsite_enabled(filter, meta),
            Self::Env(filter) => <EnvFilter as Filter<S>>::callsite_enabled(filter, meta),
        }
    }

    #[inline]
    fn event_enabled(&self, event: &Event<'_>, cx: &Context<'_, S>) -> bool {
        match self {
            Self::Targets(filter) => <Targets as Filter<S>>::event_enabled(filter, event, cx),
            Self::Env(filter) => <EnvFilter as Filter<S>>::event_enabled(filter, event, cx),
        }
    }

    #[inline]
    fn max_level_hint(&self) -> Option<LevelFilter> {
        match self {
            Self::Targets(filter) => <Targets as Filter<S>>::max_level_hint(filter),
            Self::Env(filter) => <EnvFilter as Filter<S>>::max_level_hint(filter),
        }
    }

    #[inline]
    fn on_new_span(&self, attrs: &span::Attributes<'_>, id: &Id, cx: Context<'_, S>) {
        if let Self::Env(filter) = self {
            <EnvFilter as Filter<S>>::on_new_span(filter, attrs, id, cx);
        }
    }

    #[inline]
    fn on_record(&self, id: &Id, values: &span::Record<'_>, cx: Context<'_, S>) {
        if let Self::Env(filter) = self {
            <EnvFilter as Filter<S>>::on_record(filter, id, values, cx);
        }
    }

    #[inline]
    fn on_enter(&self, id: &Id, cx: Context<'_, S>) {
        if let Self::Env(filter) = self {
            <EnvFilter as Filter<S>>::on_enter(filter, id, cx);
        }
    }

    #[inline]
    fn on_exit(&self, id: &Id, cx: Context<'_, S>) {
        if let Self::Env(filter) = self {
            <EnvFilter as Filter<S>>::on_exit(filter, id, cx);
        }
    }

    #[inline]
    fn on_close(&self, id: Id, cx: Context<'_, S>) {
        if let Self::Env(filter) = self {
            <EnvFilter as Filter<S>>::on_close(filter, id, cx);
        }
    }
}

#[derive(Debug)]
enum TargetsFilterFallback {
    Dynamic,
    Other,
}

/// Lifecycle spans bypass `DYN_LOG` only in the OTel layer. The console
/// formatter keeps its normal filter, so enabling lifecycle tracing does not
/// increase stderr logging volume.
fn otel_filters(mut config: LoggingConfig, lifecycle_enabled: bool) -> LoggingFilter {
    if lifecycle_enabled {
        config
            .log_filters
            .insert(LIFECYCLE_TARGET.to_string(), "info".to_string());
    }
    filters(config)
}

fn filters(config: LoggingConfig) -> LoggingFilter {
    let targets = match std::env::var(env_logging::DYN_LOG) {
        Ok(value) => targets_filter(&config, Some(&value)),
        Err(std::env::VarError::NotPresent) => targets_filter(&config, None),
        Err(std::env::VarError::NotUnicode(_)) => Err(TargetsFilterFallback::Other),
    };

    match targets {
        Ok(filter) => LoggingFilter::Targets(filter),
        Err(TargetsFilterFallback::Dynamic) => {
            // Logging has not been initialized yet, so write directly to stderr
            // rather than through tracing. This must remain visible even when the
            // configured dynamic filter excludes WARN-level events.
            eprintln!(
                "\n!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n\
                 !!! WARNING: DYNAMIC LOG FILTERS FORCE THE EnvFilter FALLBACK !!!\n\
                 !!! This disables Dynamo's lock-free logging fast path and can severely\n\
                 !!! degrade request performance, especially for streaming responses.\n\
                 !!! Remove span/field selectors ([...]) from DYN_LOG or log_filters to\n\
                 !!! re-enable the fast target/level filter.\n\
                 !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n"
            );
            LoggingFilter::Env(env_filter(&config))
        }
        Err(TargetsFilterFallback::Other) => LoggingFilter::Env(env_filter(&config)),
    }
}

/// Use the lock-free target/level filter when `DYN_LOG` contains no dynamic
/// span or field directives. `EnvFilter` tracks dynamic span matches behind an
/// `RwLock`, and its span lifecycle callbacks acquire that lock even when the
/// configured directives are all static.
fn targets_filter(
    config: &LoggingConfig,
    dyn_log: Option<&str>,
) -> Result<Targets, TargetsFilterFallback> {
    // `EnvFilter::parse_lossy` ignores zero-length comma-separated segments,
    // but leaves all other text untouched. In particular, do not trim here:
    // whitespace may make the directive dynamic or invalid.
    let dyn_directives = dyn_log
        .into_iter()
        .flat_map(|value| value.split(',').filter(|directive| !directive.is_empty()));

    let mut directives = Vec::new();
    for directive in dyn_directives {
        // Parsing as `Targets` is also the feature test for whether the
        // configured directive requires EnvFilter's dynamic span matching.
        targets_compatible(directive)?;
        directives.push(directive.to_string());
    }

    // EnvFilter uses the configured default only when DYN_LOG is absent or
    // contains no directives. A target-only DYN_LOG must leave other targets
    // disabled rather than inheriting the configured default level.
    if directives.is_empty() {
        directives.push(config.log_level.clone());
    }

    for (module, level) in &config.log_filters {
        let directive = format!("{module}={level}");
        match targets_compatible(&directive) {
            Ok(()) => directives.push(directive),
            Err(fallback) => match directive.parse::<Directive>() {
                // Valid span or field directives require EnvFilter's dynamic
                // matching, so do not silently drop a configured filter.
                Ok(_) => return Err(fallback),
                // Preserve the pre-fast-path warn-and-ignore behavior for
                // directives that neither parser accepts.
                Err(e) => {
                    eprintln!("Failed parsing filter '{level}' for module '{module}': {e}");
                }
            },
        }
    }

    if span_events_enabled() {
        directives.push("span_event=trace".to_string());
    }

    directives.push("request_span=trace".to_string());
    directives
        .join(",")
        .parse::<Targets>()
        .map_err(|_| TargetsFilterFallback::Other)
}

/// An opening `[` begins EnvFilter's span or field selector grammar. Targets
/// accepts some bracketed forms as literal targets or static field filters, but
/// routing every bracketed directive through EnvFilter keeps the configuration
/// language consistent. Curly braces alone remain ordinary target characters.
fn targets_compatible(directive: &str) -> Result<(), TargetsFilterFallback> {
    if directive.contains('[') {
        Err(TargetsFilterFallback::Dynamic)
    } else if directive.parse::<Targets>().is_ok() {
        Ok(())
    } else {
        Err(TargetsFilterFallback::Other)
    }
}

fn env_filter(config: &LoggingConfig) -> EnvFilter {
    let mut filter_layer = EnvFilter::builder()
        .with_default_directive(config.log_level.parse().unwrap())
        .with_env_var(env_logging::DYN_LOG)
        .from_env_lossy();

    for (module, level) in &config.log_filters {
        match format!("{module}={level}").parse::<Directive>() {
            Ok(d) => {
                filter_layer = filter_layer.add_directive(d);
            }
            Err(e) => {
                eprintln!("Failed parsing filter '{level}' for module '{module}': {e}");
            }
        }
    }

    // When span events are enabled, allow "span_event" target at all levels
    // This ensures SPAN_FIRST_ENTRY events pass the filter when emitted from on_enter
    if span_events_enabled() {
        filter_layer = filter_layer.add_directive("span_event=trace".parse().unwrap());
    }

    // Always allow infrastructure request spans regardless of DYN_LOG level.
    // This ensures request context (request_id, model, trace_id) is always
    // available on log events, even when DYN_LOG=error or DYN_LOG=warn.
    // Can be overridden via DYN_LOG=request_span=<level> if needed.
    filter_layer = filter_layer.add_directive("request_span=trace".parse().unwrap());

    filter_layer
}

/// Log a message with file and line info
/// Used by Python wrapper
pub fn log_message(level: &str, message: &str, module: &str, file: &str, line: u32) {
    let level = match level {
        "debug" => log::Level::Debug,
        "info" => log::Level::Info,
        "warn" => log::Level::Warn,
        "error" => log::Level::Error,
        "warning" => log::Level::Warn,
        _ => log::Level::Info,
    };
    log::logger().log(
        &log::Record::builder()
            .args(format_args!("{}", message))
            .level(level)
            .target(module)
            .file(Some(file))
            .line(Some(line))
            .build(),
    );
}

fn load_config() -> LoggingConfig {
    let config_path =
        std::env::var(env_logging::DYN_LOGGING_CONFIG_PATH).unwrap_or_else(|_| "".to_string());
    let figment = Figment::new()
        .merge(Serialized::defaults(LoggingConfig::default()))
        .merge(Toml::file("/opt/dynamo/etc/logging.toml"))
        .merge(Toml::file(config_path));

    figment.extract().unwrap()
}

#[derive(Serialize)]
struct JsonLog<'a> {
    time: String,
    level: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    file: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    line: Option<u32>,
    target: String,
    message: serde_json::Value,
    #[serde(flatten)]
    fields: BTreeMap<String, serde_json::Value>,
}

struct TimeFormatter {
    use_local_tz: bool,
}

impl TimeFormatter {
    fn new() -> Self {
        Self {
            use_local_tz: crate::config::use_local_timezone(),
        }
    }

    fn format_now(&self) -> String {
        if self.use_local_tz {
            chrono::Local::now()
                .format("%Y-%m-%dT%H:%M:%S%.6f%:z")
                .to_string()
        } else {
            chrono::Utc::now()
                .format("%Y-%m-%dT%H:%M:%S%.6fZ")
                .to_string()
        }
    }
}

impl FormatTime for TimeFormatter {
    fn format_time(&self, w: &mut fmt::format::Writer<'_>) -> std::fmt::Result {
        write!(w, "{}", self.format_now())
    }
}

struct CustomJsonFormatter {
    time_formatter: TimeFormatter,
}

impl CustomJsonFormatter {
    fn new() -> Self {
        Self {
            time_formatter: TimeFormatter::new(),
        }
    }
}

use once_cell::sync::Lazy;
use regex::Regex;

/// Static W3C Trace Context propagator instance to avoid repeated allocations
static TRACE_PROPAGATOR: Lazy<opentelemetry_sdk::propagation::TraceContextPropagator> =
    Lazy::new(opentelemetry_sdk::propagation::TraceContextPropagator::new);

fn parse_tracing_duration(s: &str) -> Option<u64> {
    static RE: Lazy<Regex> =
        Lazy::new(|| Regex::new(r#"^["']?\s*([0-9.]+)\s*(µs|us|ns|ms|s)\s*["']?$"#).unwrap());
    let captures = RE.captures(s)?;
    let value: f64 = captures[1].parse().ok()?;
    let unit = &captures[2];
    match unit {
        "ns" => Some((value / 1000.0) as u64),
        "µs" | "us" => Some(value as u64),
        "ms" => Some((value * 1000.0) as u64),
        "s" => Some((value * 1_000_000.0) as u64),
        _ => None,
    }
}

impl<S, N> tracing_subscriber::fmt::FormatEvent<S, N> for CustomJsonFormatter
where
    S: Subscriber + for<'a> LookupSpan<'a>,
    N: for<'a> FormatFields<'a> + 'static,
{
    fn format_event(
        &self,
        ctx: &FmtContext<'_, S, N>,
        mut writer: Writer<'_>,
        event: &Event<'_>,
    ) -> std::fmt::Result {
        let mut visitor = JsonVisitor::default();
        let time = self.time_formatter.format_now();
        event.record(&mut visitor);
        let mut message = visitor
            .fields
            .remove("message")
            .unwrap_or(serde_json::Value::String("".to_string()));

        let mut target_override: Option<String> = None;

        let current_span = event
            .parent()
            .and_then(|id| ctx.span(id))
            .or_else(|| ctx.lookup_current());
        if let Some(span) = current_span {
            let ext = span.extensions();
            let data = ext.get::<FormattedFields<N>>().unwrap();
            let span_fields: Vec<(&str, &str)> = data
                .fields
                .split(' ')
                .filter_map(|entry| entry.split_once('='))
                .collect();
            for (name, value) in span_fields {
                visitor.fields.insert(
                    name.to_string(),
                    serde_json::Value::String(value.trim_matches('"').to_string()),
                );
            }

            let busy_us = visitor
                .fields
                .remove("time.busy")
                .and_then(|v| parse_tracing_duration(&v.to_string()));
            let idle_us = visitor
                .fields
                .remove("time.idle")
                .and_then(|v| parse_tracing_duration(&v.to_string()));

            if let (Some(busy_us), Some(idle_us)) = (busy_us, idle_us) {
                visitor.fields.insert(
                    "time.busy_us".to_string(),
                    serde_json::Value::Number(busy_us.into()),
                );
                visitor.fields.insert(
                    "time.idle_us".to_string(),
                    serde_json::Value::Number(idle_us.into()),
                );
                visitor.fields.insert(
                    "time.duration_us".to_string(),
                    serde_json::Value::Number((busy_us + idle_us).into()),
                );
            }

            let is_span_created = message.as_str() == Some("SPAN_FIRST_ENTRY");
            let is_span_closed = message.as_str() == Some("close");
            if is_span_created || is_span_closed {
                target_override = Some(span.metadata().target().to_string());
                if is_span_closed {
                    message = serde_json::Value::String("SPAN_CLOSED".to_string());
                }
            }

            visitor.fields.insert(
                "span_name".to_string(),
                serde_json::Value::String(span.name().to_string()),
            );

            if let Some(tracing_context) = ext.get::<DistributedTraceContext>() {
                visitor.fields.insert(
                    "span_id".to_string(),
                    serde_json::Value::String(tracing_context.span_id.clone()),
                );
                visitor.fields.insert(
                    "trace_id".to_string(),
                    serde_json::Value::String(tracing_context.trace_id.clone()),
                );
                if let Some(parent_id) = tracing_context.parent_id.clone() {
                    visitor.fields.insert(
                        "parent_id".to_string(),
                        serde_json::Value::String(parent_id),
                    );
                } else {
                    visitor.fields.remove("parent_id");
                }
                if let Some(tracestate) = tracing_context.tracestate.clone() {
                    visitor.fields.insert(
                        "tracestate".to_string(),
                        serde_json::Value::String(tracestate),
                    );
                } else {
                    visitor.fields.remove("tracestate");
                }
                if let Some(x_request_id) = tracing_context.x_request_id.clone() {
                    visitor.fields.insert(
                        "x_request_id".to_string(),
                        serde_json::Value::String(x_request_id),
                    );
                } else {
                    visitor.fields.remove("x_request_id");
                }

                if let Some(request_id) = tracing_context.request_id.clone() {
                    visitor.fields.insert(
                        "request_id".to_string(),
                        serde_json::Value::String(request_id),
                    );
                } else {
                    visitor.fields.remove("request_id");
                }
                // Remove old field name if present
                visitor.fields.remove("x_dynamo_request_id");
            } else {
                tracing::error!(
                    "Distributed Trace Context not found, falling back to internal ids"
                );
                visitor.fields.insert(
                    "span_id".to_string(),
                    serde_json::Value::String(span.id().into_u64().to_string()),
                );
                if let Some(parent) = span.parent() {
                    visitor.fields.insert(
                        "parent_id".to_string(),
                        serde_json::Value::String(parent.id().into_u64().to_string()),
                    );
                }
            }
        } else {
            let reserved_fields = [
                "trace_id",
                "span_id",
                "parent_id",
                "span_name",
                "tracestate",
            ];
            for reserved_field in reserved_fields {
                visitor.fields.remove(reserved_field);
            }
        }
        let metadata = event.metadata();
        let log = JsonLog {
            level: metadata.level().to_string(),
            time,
            file: metadata.file(),
            line: metadata.line(),
            target: target_override.unwrap_or_else(|| metadata.target().to_string()),
            message,
            fields: visitor.fields,
        };
        let json = serde_json::to_string(&log).unwrap();
        writeln!(writer, "{json}")
    }
}

#[derive(Default)]
struct JsonVisitor {
    fields: BTreeMap<String, serde_json::Value>,
}

impl tracing::field::Visit for JsonVisitor {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        self.fields.insert(
            field.name().to_string(),
            serde_json::Value::String(format!("{value:?}")),
        );
    }

    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        if field.name() != "message" {
            match serde_json::from_str::<Value>(value) {
                Ok(json_val) => self.fields.insert(field.name().to_string(), json_val),
                Err(_) => self.fields.insert(field.name().to_string(), value.into()),
            };
        } else {
            self.fields.insert(field.name().to_string(), value.into());
        }
    }

    fn record_bool(&mut self, field: &tracing::field::Field, value: bool) {
        self.fields
            .insert(field.name().to_string(), serde_json::Value::Bool(value));
    }

    fn record_i64(&mut self, field: &tracing::field::Field, value: i64) {
        self.fields.insert(
            field.name().to_string(),
            serde_json::Value::Number(value.into()),
        );
    }

    fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
        self.fields.insert(
            field.name().to_string(),
            serde_json::Value::Number(value.into()),
        );
    }

    fn record_f64(&mut self, field: &tracing::field::Field, value: f64) {
        use serde_json::value::Number;
        self.fields.insert(
            field.name().to_string(),
            serde_json::Value::Number(Number::from_f64(value).unwrap_or(0.into())),
        );
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::otlp::DEFAULT_OTLP_ENDPOINT;
    use anyhow::{Result, anyhow};
    use chrono::{DateTime, Utc};
    use jsonschema::{Draft, JSONSchema};
    use opentelemetry_sdk::trace::SdkTracerProvider;
    use serde_json::Value;
    use std::fs::File;
    use std::io::{BufRead, BufReader};
    use std::time::{Duration, Instant};
    use stdio_override::*;
    use tempfile::NamedTempFile;

    /// With no `DistributedTraceIdLayer` (plain registry), the handler must still see the
    /// id the request span minted rather than minting a second one.
    #[test]
    fn span_request_id_is_readable_without_distributed_trace_layer() {
        let subscriber = tracing_subscriber::registry();
        tracing::subscriber::with_default(subscriber, || {
            let req = Request::builder()
                .uri("/v1/chat/completions")
                .body(())
                .unwrap();
            let span = make_inference_request_span(&req);
            let minted = span.in_scope(|| {
                assert!(get_distributed_tracing_context().is_none());
                current_span_request_id().expect("id on the request span")
            });
            Uuid::parse_str(&minted).expect("minted id is a UUID");
            // Child spans resolve through their ancestor.
            let child_id =
                span.in_scope(|| tracing::info_span!("child").in_scope(current_span_request_id));
            assert_eq!(child_id.as_deref(), Some(minted.as_str()));
            // Outside any request span there is nothing to reuse.
            assert!(current_span_request_id().is_none());
            // Each request gets its own id.
            let other = make_inference_request_span(&req);
            assert_ne!(other.in_scope(current_span_request_id), Some(minted));
        });
    }

    /// A static DEBUG event callsite, for asking a dispatcher how it registers one.
    struct DebugCallsite;
    static DEBUG_CALLSITE: DebugCallsite = DebugCallsite;
    static DEBUG_EVENT: tracing::Metadata<'static> = tracing::Metadata::new(
        "disabled debug event",
        "dynamo_runtime::logging::tests",
        tracing::Level::DEBUG,
        None,
        None,
        None,
        tracing::field::FieldSet::new(&[], tracing::callsite::Identifier(&DEBUG_CALLSITE)),
        tracing::metadata::Kind::EVENT,
    );
    impl tracing::callsite::Callsite for DebugCallsite {
        fn set_interest(&self, _: tracing::subscriber::Interest) {}
        fn metadata(&self) -> &tracing::Metadata<'_> {
            &DEBUG_EVENT
        }
    }

    fn default_console_filter() -> LoggingFilter {
        LoggingFilter::Targets(
            targets_filter(&LoggingConfig::default(), None).expect("default config uses Targets"),
        )
    }

    /// With NVTX off, a callsite every filter rejects must still register as `never`, so
    /// a disabled `debug!` costs one cached check. An absent `Option` layer would answer
    /// `always` and degrade it to `sometimes`; that is why the stacks are built separately.
    #[test]
    fn disabled_callsites_stay_never_with_and_without_the_nvtx_layer() {
        let off = registry_dispatch!(None, |base| base.with(console_layer(
            ConsoleLogFormat::Readable,
            FmtSpan::NONE,
            default_console_filter()
        )));
        assert!(off.register_callsite(&DEBUG_EVENT).is_never());

        #[cfg(feature = "nvtx")]
        {
            let on = registry_dispatch!(Some(default_console_filter()), |base| base.with(
                console_layer(
                    ConsoleLogFormat::Readable,
                    FmtSpan::NONE,
                    default_console_filter()
                )
            ));
            assert!(on.register_callsite(&DEBUG_EVENT).is_never());
        }

        // The failure mode the separate stacks avoid.
        let with_absent_layer = tracing::Dispatch::new(
            tracing_subscriber::registry()
                .with(None::<tracing_subscriber::layer::Identity>)
                .with(console_layer(
                    ConsoleLogFormat::Readable,
                    FmtSpan::NONE,
                    default_console_filter(),
                )),
        );
        assert!(
            with_absent_layer
                .register_callsite(&DEBUG_EVENT)
                .is_sometimes()
        );
    }

    #[test]
    fn unset_dyn_log_uses_configured_default() {
        let filter = targets_filter(&LoggingConfig::default(), None)
            .expect("an unset DYN_LOG should use Targets");

        assert!(filter.would_enable("request_span", &tracing::Level::TRACE));
        assert!(filter.would_enable("unlisted_target", &tracing::Level::INFO));
        assert!(!filter.would_enable("unlisted_target", &tracing::Level::DEBUG));
        assert!(!filter.would_enable("tower", &tracing::Level::WARN));
    }

    #[test]
    fn empty_dyn_log_uses_configured_default() {
        for dyn_log in ["", ",,"] {
            let filter = targets_filter(&LoggingConfig::default(), Some(dyn_log))
                .expect("an empty DYN_LOG should use Targets");

            assert!(filter.would_enable("request_span", &tracing::Level::TRACE));
            assert!(filter.would_enable("unlisted_target", &tracing::Level::INFO));
            assert!(!filter.would_enable("unlisted_target", &tracing::Level::DEBUG));
            assert!(!filter.would_enable("tower", &tracing::Level::WARN));
        }
    }

    #[test]
    fn target_only_dyn_log_does_not_use_configured_default() {
        let filter = targets_filter(
            &LoggingConfig::default(),
            Some("dynamo_runtime::logging=debug"),
        )
        .expect("target/level directives should use Targets");

        assert!(filter.would_enable("request_span", &tracing::Level::TRACE));
        assert!(!filter.would_enable("unlisted_target", &tracing::Level::INFO));
        assert!(!filter.would_enable("unlisted_target", &tracing::Level::DEBUG));
        assert!(filter.would_enable("dynamo_runtime::logging::child", &tracing::Level::DEBUG));
        assert!(!filter.would_enable("tower", &tracing::Level::WARN));
    }

    #[test]
    fn trailing_empty_dyn_log_segments_do_not_enable_trace() {
        let filter = targets_filter(
            &LoggingConfig::default(),
            Some("dynamo_runtime::logging=debug,"),
        )
        .expect("target/level directives should use Targets");

        assert!(filter.would_enable("dynamo_runtime::logging", &tracing::Level::DEBUG));
        assert!(!filter.would_enable("unlisted_target", &tracing::Level::TRACE));
    }

    #[test]
    fn dynamic_span_directives_fall_back_to_env_filter() {
        assert!(matches!(
            targets_filter(
                &LoggingConfig::default(),
                Some("dynamo_runtime[request{model=foo}]=debug"),
            ),
            Err(TargetsFilterFallback::Dynamic)
        ));
    }

    #[test]
    fn span_selector_dyn_log_falls_back_to_env_filter() {
        assert!(matches!(
            targets_filter(
                &LoggingConfig::default(),
                Some("dynamo_runtime[request]=debug"),
            ),
            Err(TargetsFilterFallback::Dynamic)
        ));
    }

    #[test]
    fn field_presence_dyn_log_falls_back_to_env_filter() {
        assert!(matches!(
            targets_filter(
                &LoggingConfig::default(),
                Some("dynamo_runtime[{request_id}]=debug"),
            ),
            Err(TargetsFilterFallback::Dynamic)
        ));
    }

    #[test]
    fn dynamic_log_filters_fall_back_to_env_filter() {
        let config = LoggingConfig {
            log_level: DEFAULT_FILTER_LEVEL.to_string(),
            log_filters: HashMap::from([(
                "dynamo_runtime[request{model=foo}]".to_string(),
                "debug".to_string(),
            )]),
        };

        assert!(matches!(
            targets_filter(&config, None),
            Err(TargetsFilterFallback::Dynamic)
        ));
    }

    #[test]
    fn span_selector_log_filters_fall_back_to_env_filter() {
        let config = LoggingConfig {
            log_level: DEFAULT_FILTER_LEVEL.to_string(),
            log_filters: HashMap::from([(
                "dynamo_runtime[request]".to_string(),
                "debug".to_string(),
            )]),
        };

        assert!(matches!(
            targets_filter(&config, None),
            Err(TargetsFilterFallback::Dynamic)
        ));
    }

    #[test]
    fn field_presence_log_filters_fall_back_to_env_filter() {
        let config = LoggingConfig {
            log_level: DEFAULT_FILTER_LEVEL.to_string(),
            log_filters: HashMap::from([(
                "dynamo_runtime[{request_id}]".to_string(),
                "debug".to_string(),
            )]),
        };

        assert!(matches!(
            targets_filter(&config, None),
            Err(TargetsFilterFallback::Dynamic)
        ));
    }

    #[test]
    fn trace_sample_ratio_is_optional_and_bounded() {
        assert_eq!(parse_trace_sample_ratio(None), None);
        assert_eq!(parse_trace_sample_ratio(Some("0")), Some(0.0));
        assert_eq!(parse_trace_sample_ratio(Some("0.01")), Some(0.01));
        assert_eq!(parse_trace_sample_ratio(Some("1")), Some(1.0));
        assert_eq!(parse_trace_sample_ratio(Some("-0.1")), None);
        assert_eq!(parse_trace_sample_ratio(Some("1.1")), None);
        assert_eq!(parse_trace_sample_ratio(Some("nan")), None);
        assert_eq!(parse_trace_sample_ratio(Some("bad")), None);
    }

    static LOG_LINE_SCHEMA: &str = r#"
    {
      "$schema": "http://json-schema.org/draft-07/schema#",
      "title": "Runtime Log Line",
      "type": "object",
      "required": [
        "file",
        "level",
        "line",
        "message",
        "target",
        "time"
      ],
      "properties": {
        "file":      { "type": "string" },
        "level":     { "type": "string", "enum": ["ERROR", "WARN", "INFO", "DEBUG", "TRACE"] },
        "line":      { "type": "integer" },
        "message":   { "type": "string" },
        "target":    { "type": "string" },
        "time":      { "type": "string", "format": "date-time" },
        "span_id":   { "type": "string", "pattern": "^[a-f0-9]{16}$" },
        "parent_id": { "type": "string", "pattern": "^[a-f0-9]{16}$" },
        "trace_id":  { "type": "string", "pattern": "^[a-f0-9]{32}$" },
        "span_name": { "type": "string" },
        "time.busy_us":     { "type": "integer" },
        "time.duration_us": { "type": "integer" },
        "time.idle_us":     { "type": "integer" },
        "tracestate": { "type": "string" }
      },
      "additionalProperties": true
    }
    "#;

    #[tracing::instrument(skip_all)]
    async fn parent() {
        tracing::trace!(message = "parent!");
        if let Some(my_ctx) = get_distributed_tracing_context() {
            tracing::info!(my_trace_id = my_ctx.trace_id);
        }
        child().await;
    }

    #[tracing::instrument(skip_all)]
    async fn child() {
        tracing::trace!(message = "child");
        if let Some(my_ctx) = get_distributed_tracing_context() {
            tracing::info!(my_trace_id = my_ctx.trace_id);
        }
        grandchild().await;
    }

    #[tracing::instrument(skip_all)]
    async fn grandchild() {
        tracing::trace!(message = "grandchild");
        if let Some(my_ctx) = get_distributed_tracing_context() {
            tracing::info!(my_trace_id = my_ctx.trace_id);
        }
    }

    pub fn load_log(file_name: &str) -> Result<Vec<serde_json::Value>> {
        let schema_json: Value =
            serde_json::from_str(LOG_LINE_SCHEMA).expect("schema parse failure");
        let compiled_schema = JSONSchema::options()
            .with_draft(Draft::Draft7)
            .compile(&schema_json)
            .expect("Invalid schema");

        let f = File::open(file_name)?;
        let reader = BufReader::new(f);
        let mut result = Vec::new();

        for (line_num, line) in reader.lines().enumerate() {
            let line = line?;
            let val: Value = serde_json::from_str(&line)
                .map_err(|e| anyhow!("Line {}: invalid JSON: {}", line_num + 1, e))?;

            if let Err(errors) = compiled_schema.validate(&val) {
                let errs = errors.map(|e| e.to_string()).collect::<Vec<_>>().join("; ");
                return Err(anyhow!(
                    "Line {}: JSON Schema Validation errors: {}",
                    line_num + 1,
                    errs
                ));
            }
            println!("{}", val);
            result.push(val);
        }
        Ok(result)
    }

    // Field validators (W3C Trace Context): each rule is tested directly here.
    // The parse_traceparent tests below only cover parsing/structure + wiring,
    // not the per-field rules.

    #[test]
    fn is_valid_trace_id_requires_32_hex() {
        assert!(is_valid_trace_id(&"a".repeat(32)));
        assert!(is_valid_trace_id("0123456789abcdefABCDEF0123456789")); // case-insensitive
        assert!(!is_valid_trace_id(&"1".repeat(31))); // too short
        assert!(!is_valid_trace_id(&"1".repeat(33))); // too long
        assert!(!is_valid_trace_id(&format!("{}g", "1".repeat(31)))); // non-hex
        assert!(!is_valid_trace_id("")); // empty
    }

    #[test]
    fn is_valid_span_id_requires_16_hex() {
        assert!(is_valid_span_id(&"2".repeat(16)));
        assert!(!is_valid_span_id(&"2".repeat(15))); // too short
        assert!(!is_valid_span_id(&"2".repeat(17))); // too long
        assert!(!is_valid_span_id(&format!("{}g", "2".repeat(15)))); // non-hex
        assert!(!is_valid_span_id("")); // empty
    }

    #[test]
    fn is_valid_trace_flags_requires_2_hex() {
        assert!(is_valid_trace_flags("00"));
        assert!(is_valid_trace_flags("ff")); // any 2 hex digits are structurally valid
        assert!(is_valid_trace_flags("0A")); // case-insensitive
        assert!(!is_valid_trace_flags("0")); // too short
        assert!(!is_valid_trace_flags("000")); // too long
        assert!(!is_valid_trace_flags("0x")); // non-hex
    }

    #[test]
    fn parse_traceparent_happy_path() {
        assert_eq!(
            parse_traceparent("00-11111111111111111111111111111111-2222222222222222-01"),
            (
                Some("11111111111111111111111111111111".to_string()),
                Some("2222222222222222".to_string()),
                Some("01".to_string()),
            )
        );

        // Future versions are accepted and unsupported flag bits are cleared.
        let (trace_id, _, trace_flags) =
            parse_traceparent("01-11111111111111111111111111111111-2222222222222222-09");
        assert_eq!(
            trace_id.as_deref(),
            Some("11111111111111111111111111111111")
        );
        assert_eq!(trace_flags.as_deref(), Some("01"));
    }

    #[test]
    fn parse_traceparent_rejects_malformed() {
        // Wrong number of `-`-separated segments.
        assert_eq!(parse_traceparent("00-1111-2222"), (None, None, None)); // 3 segments
        assert_eq!(
            parse_traceparent("00-11111111111111111111111111111111-2222222222222222-00-extra"),
            (None, None, None)
        ); // 5 segments

        // All-or-nothing: any single invalid field rejects the whole parse.
        // (Per-field rules are covered by the is_valid_* tests above.)
        for tp in [
            "ff-11111111111111111111111111111111-2222222222222222-01", // bad version
            "00-bad-2222222222222222-01",                              // bad trace_id
            "00-11111111111111111111111111111111-bad-01",              // bad span_id
            "00-11111111111111111111111111111111-2222222222222222-0x", // bad flags
            "00-11111111111111111111111111111111-2222222222222222-0B", // uppercase flags
        ] {
            assert_eq!(
                parse_traceparent(tp),
                (None, None, None),
                "should reject: {tp}"
            );
        }
    }

    #[test]
    fn parse_traceparent_masks_unknown_version_00_flags() {
        // `03` is sampled plus the W3C Level 2 random-trace-id flag.
        for (flags, expected) in [("03", "01"), ("fe", "00")] {
            let (trace_id, _, trace_flags) = parse_traceparent(&format!(
                "00-11111111111111111111111111111111-2222222222222222-{flags}"
            ));
            assert!(trace_id.is_some(), "flags {flags}");
            assert_eq!(trace_flags.as_deref(), Some(expected), "flags {flags}");
        }
    }

    #[test]
    fn trace_parent_from_headers_preserves_unsampled_flag() {
        let mut headers = async_nats::HeaderMap::new();
        headers.insert(
            "traceparent",
            "00-11111111111111111111111111111111-2222222222222222-00",
        );

        let trace_parent = TraceParent::from_headers(&headers);

        assert_eq!(
            trace_parent.trace_id.as_deref(),
            Some("11111111111111111111111111111111")
        );
        assert_eq!(trace_parent.parent_id.as_deref(), Some("2222222222222222"));
        assert_eq!(trace_parent.trace_flags.as_deref(), Some("00"));
    }

    #[test]
    fn distributed_context_creates_traceparent_with_stored_flags() {
        let context = DistributedTraceContext {
            trace_id: "11111111111111111111111111111111".to_string(),
            span_id: "2222222222222222".to_string(),
            trace_flags: "00".to_string(),
            parent_id: None,
            tracestate: None,
            x_request_id: None,
            request_id: None,
        };

        assert_eq!(
            context.create_traceparent(),
            "00-11111111111111111111111111111111-2222222222222222-00"
        );
    }

    #[test]
    fn inject_trace_headers_preserves_current_span_flags() {
        // Use the core `set_default` (not `SubscriberInitExt::set_default`, which
        // also installs the global `log` LogTracer and would poison a later
        // `logging::init()` with SetLoggerError).
        let _interest_guard = crate::test_utils::tracing_interest_guard();
        let _guard = tracing::subscriber::set_default(
            tracing_subscriber::registry().with(DistributedTraceIdLayer),
        );
        let span = tracing::info_span!(
            "root",
            trace_id = "11111111111111111111111111111111",
            span_id = "2222222222222222",
            trace_flags = "00"
        );
        let _enter = span.enter();
        let mut headers = std::collections::HashMap::new();

        inject_trace_headers_into_map(&mut headers);

        assert_eq!(
            headers.get("traceparent").map(String::as_str),
            Some("00-11111111111111111111111111111111-2222222222222222-00")
        );
    }

    #[test]
    fn request_span_preserves_inbound_trace_flags() {
        // Use the core `set_default` (not `SubscriberInitExt::set_default`, which
        // also installs the global `log` LogTracer and would poison a later
        // `logging::init()` with SetLoggerError).
        let _interest_guard = crate::test_utils::tracing_interest_guard();
        let _guard = tracing::subscriber::set_default(
            tracing_subscriber::registry().with(DistributedTraceIdLayer),
        );
        let req = Request::builder()
            .header(
                "traceparent",
                "00-11111111111111111111111111111111-2222222222222222-00",
            )
            .body(())
            .unwrap();
        let trace_parent = TraceParent::from_headers(req.headers());
        let span = tracing::info_span!(
            "root",
            trace_id = trace_parent.trace_id,
            span_id = "3333333333333333",
            parent_id = trace_parent.parent_id,
            trace_flags = trace_parent.trace_flags
        );
        let _enter = span.enter();
        let mut headers = std::collections::HashMap::new();

        inject_trace_headers_into_map(&mut headers);

        assert_eq!(
            headers.get("traceparent").map(String::as_str),
            Some("00-11111111111111111111111111111111-3333333333333333-00")
        );
    }

    #[test]
    fn http_request_spans_mint_request_id_and_ignore_client_headers() {
        let provider = SdkTracerProvider::builder().build();
        let tracer = provider.tracer("test");
        // Core `set_default`: `SubscriberInitExt::set_default` installs the global `log`
        // LogTracer, which would make a later `logging::init()` fail with SetLoggerError.
        let _guard = tracing::subscriber::set_default(
            tracing_subscriber::registry()
                .with(tracing_opentelemetry::layer().with_tracer(tracer))
                .with(DistributedTraceIdLayer),
        );
        let client_id = "11111111-2222-3333-4444-555555555555";
        let make_req = || {
            Request::builder()
                .header("request-id", client_id)
                .header("x-dynamo-request-id", client_id)
                .header("x-request-id", "client-correlation")
                .body(())
                .unwrap()
        };

        let mut seen = Vec::new();
        for make_span in [
            make_inference_request_span::<()>,
            make_inference_request_span::<()>,
            make_system_request_span::<()>,
        ] {
            let span = make_span(&make_req());
            let _enter = span.enter();
            let ctx = get_distributed_tracing_context().expect("span has trace context");
            let request_id = ctx.request_id.expect("span has a request_id");
            assert_ne!(request_id, client_id);
            assert!(Uuid::parse_str(&request_id).is_ok());
            assert_eq!(ctx.x_request_id.as_deref(), Some("client-correlation"));
            seen.push(request_id);
        }
        assert_ne!(seen[0], seen[1], "each HTTP request must get its own id");

        let trace_parent = TraceParent::from_headers(make_req().headers());
        assert_eq!(trace_parent.request_id.as_deref(), Some(client_id));
    }

    #[test]
    fn root_context_uses_otel_unsampled_decision() {
        let provider = SdkTracerProvider::builder()
            .with_sampler(opentelemetry_sdk::trace::Sampler::AlwaysOff)
            .build();
        let tracer = provider.tracer("test");
        // Core `set_default` (not `SubscriberInitExt::set_default`) to avoid
        // installing the global `log` LogTracer, which would poison a later
        // `logging::init()` with SetLoggerError.
        let _interest_guard = crate::test_utils::tracing_interest_guard();
        let _guard = tracing::subscriber::set_default(
            tracing_subscriber::registry()
                .with(tracing_opentelemetry::layer().with_tracer(tracer))
                .with(DistributedTraceIdLayer),
        );
        let span = tracing::info_span!("root");
        let _enter = span.enter();
        let mut headers = std::collections::HashMap::new();

        inject_trace_headers_into_map(&mut headers);

        assert!(headers["traceparent"].ends_with("-00"));
        assert_eq!(
            get_distributed_tracing_context()
                .as_ref()
                .map(|ctx| ctx.trace_flags.as_str()),
            Some("00")
        );
    }

    #[test]
    fn root_context_uses_otel_sampled_decision() {
        let provider = SdkTracerProvider::builder()
            .with_sampler(opentelemetry_sdk::trace::Sampler::AlwaysOn)
            .build();
        let tracer = provider.tracer("test");
        // Core `set_default` (not `SubscriberInitExt::set_default`) to avoid
        // installing the global `log` LogTracer, which would poison a later
        // `logging::init()` with SetLoggerError.
        let _interest_guard = crate::test_utils::tracing_interest_guard();
        let _guard = tracing::subscriber::set_default(
            tracing_subscriber::registry()
                .with(tracing_opentelemetry::layer().with_tracer(tracer))
                .with(DistributedTraceIdLayer),
        );
        let span = tracing::info_span!("root");
        let _enter = span.enter();
        let mut headers = std::collections::HashMap::new();

        inject_trace_headers_into_map(&mut headers);

        assert!(headers["traceparent"].ends_with("-01"));
        assert_eq!(
            get_distributed_tracing_context()
                .as_ref()
                .map(|ctx| ctx.trace_flags.as_str()),
            Some("01")
        );
    }

    #[tokio::test]
    async fn test_json_log_capture() -> Result<()> {
        #[allow(clippy::redundant_closure_call)]
        let _ = temp_env::async_with_vars(
            [(env_logging::DYN_LOGGING_JSONL, Some("1"))],
            (async || {
                let tmp_file = NamedTempFile::new().unwrap();
                let file_name = tmp_file.path().to_str().unwrap();
                let guard = StderrOverride::from_file(file_name)?;
                init();
                parent().await;
                drop(guard);

                let lines = load_log(file_name)?;

                // 1. Extract the dynamically generated trace ID and validate consistency
                // All logs should have the same trace_id since they're part of the same trace
                // Skip any initialization logs that don't have trace_id (e.g., OTLP setup messages)
                //
                // Note: This test can fail if logging was already initialized by another test running
                // in parallel. Logging initialization is global (Once) and can only happen once per process.
                // If no trace_id is found, skip validation gracefully.
                let Some(trace_id) = lines
                    .iter()
                    .find_map(|log_line| log_line.get("trace_id").and_then(|v| v.as_str()))
                    .map(|s| s.to_string())
                else {
                    // Skip test if logging was already initialized - we can't control the output format
                    return Ok(());
                };

                // Verify trace_id is not a zero/invalid ID
                assert_ne!(
                    trace_id, "00000000000000000000000000000000",
                    "trace_id should not be a zero/invalid ID"
                );
                assert!(
                    !trace_id.chars().all(|c| c == '0'),
                    "trace_id should not be all zeros"
                );

                // Verify all logs have the same trace_id
                for log_line in &lines {
                    if let Some(line_trace_id) = log_line.get("trace_id") {
                        assert_eq!(
                            line_trace_id.as_str().unwrap(),
                            &trace_id,
                            "All logs should have the same trace_id"
                        );
                    }
                }

                // Validate my_trace_id matches the actual trace ID
                for log_line in &lines {
                    if let Some(my_trace_id) = log_line.get("my_trace_id") {
                        assert_eq!(
                            my_trace_id,
                            &serde_json::Value::String(trace_id.clone()),
                            "my_trace_id should match the trace_id from distributed tracing context"
                        );
                    }
                }

                // 2. Validate span IDs exist and are properly formatted
                let mut span_ids_seen: std::collections::HashSet<String> = std::collections::HashSet::new();
                let mut span_timestamps: std::collections::HashMap<String, DateTime<Utc>> = std::collections::HashMap::new();

                for log_line in &lines {
                    if let Some(span_id) = log_line.get("span_id") {
                        let span_id_str = span_id.as_str().unwrap();
                        assert!(
                            is_valid_span_id(span_id_str),
                            "Invalid span_id format: {}",
                            span_id_str
                        );
                        span_ids_seen.insert(span_id_str.to_string());
                    }

                    // Validate timestamp format and track span timestamps
                    if let Some(time_str) = log_line.get("time").and_then(|v| v.as_str()) {
                        let timestamp = DateTime::parse_from_rfc3339(time_str)
                            .expect("All timestamps should be valid RFC3339 format")
                            .with_timezone(&Utc);

                        // Track timestamp for each span_name
                        if let Some(span_name) = log_line.get("span_name").and_then(|v| v.as_str()) {
                            span_timestamps.insert(span_name.to_string(), timestamp);
                        }
                    }
                }

                // 3. Validate parent-child span relationships
                // Extract span IDs for each span by looking at their log messages
                let parent_span_id = lines
                    .iter()
                    .find(|log_line| {
                        log_line.get("span_name")
                            .and_then(|v| v.as_str()) == Some("parent")
                    })
                    .and_then(|log_line| {
                        log_line.get("span_id")
                            .and_then(|v| v.as_str())
                            .map(|s| s.to_string())
                    })
                    .expect("Should find parent span with span_id");

                let child_span_id = lines
                    .iter()
                    .find(|log_line| {
                        log_line.get("span_name")
                            .and_then(|v| v.as_str()) == Some("child")
                    })
                    .and_then(|log_line| {
                        log_line.get("span_id")
                            .and_then(|v| v.as_str())
                            .map(|s| s.to_string())
                    })
                    .expect("Should find child span with span_id");

                let grandchild_span_id = lines
                    .iter()
                    .find(|log_line| {
                        log_line.get("span_name")
                            .and_then(|v| v.as_str()) == Some("grandchild")
                    })
                    .and_then(|log_line| {
                        log_line.get("span_id")
                            .and_then(|v| v.as_str())
                            .map(|s| s.to_string())
                    })
                    .expect("Should find grandchild span with span_id");

                // Verify span IDs are unique
                assert_ne!(parent_span_id, child_span_id, "Parent and child should have different span IDs");
                assert_ne!(child_span_id, grandchild_span_id, "Child and grandchild should have different span IDs");
                assert_ne!(parent_span_id, grandchild_span_id, "Parent and grandchild should have different span IDs");

                // Verify parent span has no parent_id
                for log_line in &lines {
                    if let Some(span_name) = log_line.get("span_name")
                        && let Some(span_name_str) = span_name.as_str()
                        && span_name_str == "parent"
                    {
                        assert!(
                            log_line.get("parent_id").is_none(),
                            "Parent span should not have a parent_id"
                        );
                    }
                }

                // Verify child span's parent_id is parent_span_id
                for log_line in &lines {
                    if let Some(span_name) = log_line.get("span_name")
                        && let Some(span_name_str) = span_name.as_str()
                        && span_name_str == "child"
                    {
                        let parent_id = log_line.get("parent_id")
                            .and_then(|v| v.as_str())
                            .expect("Child span should have a parent_id");
                        assert_eq!(
                            parent_id,
                            parent_span_id,
                            "Child's parent_id should match parent's span_id"
                        );
                    }
                }

                // Verify grandchild span's parent_id is child_span_id
                for log_line in &lines {
                    if let Some(span_name) = log_line.get("span_name")
                        && let Some(span_name_str) = span_name.as_str()
                        && span_name_str == "grandchild"
                    {
                        let parent_id = log_line.get("parent_id")
                            .and_then(|v| v.as_str())
                            .expect("Grandchild span should have a parent_id");
                        assert_eq!(
                            parent_id,
                            child_span_id,
                            "Grandchild's parent_id should match child's span_id"
                        );
                    }
                }

                // 4. Validate timestamp ordering - spans should log in execution order
                let parent_time = span_timestamps.get("parent")
                    .expect("Should have timestamp for parent span");
                let child_time = span_timestamps.get("child")
                    .expect("Should have timestamp for child span");
                let grandchild_time = span_timestamps.get("grandchild")
                    .expect("Should have timestamp for grandchild span");

                // Parent logs first (or at same time), then child, then grandchild
                assert!(
                    parent_time <= child_time,
                    "Parent span should log before or at same time as child span (parent: {}, child: {})",
                    parent_time,
                    child_time
                );
                assert!(
                    child_time <= grandchild_time,
                    "Child span should log before or at same time as grandchild span (child: {}, grandchild: {})",
                    child_time,
                    grandchild_time
                );

                Ok::<(), anyhow::Error>(())
            })(),
        )
        .await;
        Ok(())
    }

    #[test]
    fn test_otlp_export_works_without_json_logging() {
        use std::process::Command;

        let output = Command::new("cargo")
            .args([
                "test",
                "-p",
                "dynamo-runtime",
                "logging::tests::test_otlp_export_without_json_logging_subprocess",
                "--",
                "--exact",
                "--nocapture",
            ])
            .env("OTEL_EXPORT_ENABLED", "1")
            .env_remove("DYN_LOGGING_CONSOLE_FORMAT")
            .env_remove("DYN_LOGGING_JSONL")
            .output()
            .expect("Failed to execute subprocess test");

        let stderr = String::from_utf8_lossy(&output.stderr);
        if !output.status.success() {
            eprintln!(
                "=== STDOUT ===\n{}",
                String::from_utf8_lossy(&output.stdout)
            );
            eprintln!("=== STDERR ===\n{}", stderr);
        }

        assert!(
            output.status.success(),
            "Subprocess test failed with exit code: {:?}",
            output.status.code()
        );
        assert!(
            !stderr.contains("has no effect without DYN_LOGGING_JSONL"),
            "OTLP export should not depend on JSONL logging: {stderr}"
        );
        assert!(
            stderr.contains("OpenTelemetry OTLP export enabled (traces and logs)"),
            "OTLP export should initialize with readable logging: {stderr}"
        );
    }

    #[tokio::test]
    async fn test_otlp_export_without_json_logging_subprocess() {
        if std::env::var("OTEL_EXPORT_ENABLED").is_err() {
            return;
        }

        init();
        tracing::info!("readable log with OTLP export");
    }

    /// The signal switches select traces only, logs only, or neither, checked through
    /// the startup lines of a fresh subprocess (logging init is process-global). How the
    /// values resolve is covered by `signal_exporter_overrides_legacy_switch`, and both
    /// signals by `test_otlp_export_works_without_json_logging`.
    #[test]
    fn otlp_signal_exporters_select_traces_and_logs_independently() {
        use std::process::Command;

        // (OTEL_EXPORT_ENABLED, OTEL_TRACES_EXPORTER, OTEL_LOGS_EXPORTER,
        //  OTEL_EXPORTER_OTLP_TRACES_ENDPOINT, expected stderr lines)
        let cases: [(_, _, _, Option<&str>, &[&str]); 4] = [
            (
                Some("1"),
                None,
                Some("none"),
                None,
                &[
                    "OpenTelemetry OTLP export enabled (traces only)",
                    "OTEL_LOGS_EXPORTER=none disables this signal's OTLP export",
                ],
            ),
            (
                None,
                None,
                Some("otlp"),
                None,
                &["OpenTelemetry OTLP export enabled (logs only)"],
            ),
            (
                Some("1"),
                Some("none"),
                Some("none"),
                None,
                &["OpenTelemetry OTLP export disabled"],
            ),
            // An endpoint the exporter can't use (BuildKit sets this one in `RUN` steps)
            // disables the signal with a warning instead of failing startup.
            (
                None,
                Some("otlp"),
                None,
                Some("unix:///dev/otel-grpc.sock"),
                &[
                    "WARNING: OTLP trace export to 'unix:///dev/otel-grpc.sock' disabled",
                    "OpenTelemetry OTLP export disabled",
                ],
            ),
        ];

        for (legacy, traces, logs, traces_endpoint, expected) in cases {
            let mut command = Command::new("cargo");
            command
                .args([
                    "test",
                    "-p",
                    "dynamo-runtime",
                    "logging::tests::otlp_signal_exporters_subprocess",
                    "--",
                    "--exact",
                    "--nocapture",
                ])
                .env("DYN_TEST_OTLP_SIGNAL_CHILD", "1")
                // JSONL keeps trace context on when every exporter is off, so the
                // status line is still logged.
                .env("DYN_LOGGING_CONSOLE_FORMAT", "jsonl")
                .env_remove("DYN_LOGGING_JSONL")
                // Don't let host-inherited endpoint or protocol settings change how the
                // child builds its exporters; only the signal switches vary per case.
                .env_remove("OTEL_EXPORTER_OTLP_PROTOCOL")
                .env_remove("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL")
                .env_remove("OTEL_EXPORTER_OTLP_LOGS_PROTOCOL")
                .env_remove("OTEL_EXPORTER_OTLP_ENDPOINT")
                .env_remove("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
                .env_remove("OTEL_EXPORTER_OTLP_LOGS_ENDPOINT");
            for (name, value) in [
                ("OTEL_EXPORT_ENABLED", legacy),
                ("OTEL_TRACES_EXPORTER", traces),
                ("OTEL_LOGS_EXPORTER", logs),
                ("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", traces_endpoint),
            ] {
                match value {
                    Some(value) => command.env(name, value),
                    None => command.env_remove(name),
                };
            }
            let output = command.output().expect("failed to run subprocess");

            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                output.status.success(),
                "subprocess failed for {legacy:?}/{traces:?}/{logs:?}:\n{stderr}"
            );
            for line in expected {
                assert!(
                    stderr.contains(line),
                    "expected `{line}` for {legacy:?}/{traces:?}/{logs:?}:\n{stderr}"
                );
            }
        }
    }

    /// Child half of `otlp_signal_exporters_select_traces_and_logs_independently`;
    /// a no-op unless launched by that test.
    #[test]
    fn otlp_signal_exporters_subprocess() {
        if std::env::var("DYN_TEST_OTLP_SIGNAL_CHILD").is_err() {
            return;
        }

        init();
        tracing::info!("otlp signal selection smoke log");
    }

    #[test]
    fn otlp_sync_init_connects_without_ambient_runtime() {
        use std::process::Command;
        use std::time::Duration;

        // Both settings — JSONL=1 + OTEL=1 is the combo that used to panic.
        for jsonl in ["0", "1"] {
            // (a) Parent owns a TCP listener; the child's exporter must connect to it.
            //     Port 0 = "OS, pick any free port", then read back which one.
            let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind loopback");
            let addr = listener.local_addr().expect("get local addr");

            // (b) Accept ONE connection on a helper thread; tell us via a channel.
            let (tx, rx) = std::sync::mpsc::channel();
            let accept = std::thread::spawn(move || {
                if listener.accept().is_ok() {
                    let _ = tx.send(()); // signal "a connection arrived"
                }
            });

            // (c) Re-run as a fresh subprocess, running ONLY the child test.
            let output = Command::new("cargo")
                .args([
                    "test",
                    "-p",
                    "dynamo-runtime",
                    "logging::tests::otlp_sync_init_connects_subprocess",
                    "--",
                    "--exact",
                    "--nocapture",
                ])
                .env("OTEL_EXPORT_ENABLED", "1")
                .env("DYN_LOGGING_JSONL", jsonl)
                .env("OTEL_EXPORTER_OTLP_ENDPOINT", format!("http://{addr}"))
                // Don't let host-inherited per-signal overrides redirect an exporter
                // away from our listener or change its protocol.
                .env_remove("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
                .env_remove("OTEL_EXPORTER_OTLP_LOGS_ENDPOINT")
                .env_remove("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL")
                .env_remove("OTEL_EXPORTER_OTLP_LOGS_PROTOCOL")
                .env("OTEL_BSP_SCHEDULE_DELAY", "100") // flush fast (ms) so it connects promptly
                .output()
                .expect("failed to run subprocess");

            // (d) it must NOT panic, for both JSONL modes.
            assert!(
                output.status.success(),
                "sync init subprocess (JSONL={jsonl}) failed:\n{}",
                String::from_utf8_lossy(&output.stderr),
            );

            // (e) The real proof: the exporter actually connected → the persistent
            //     runtime is alive and DRIVEN.
            rx.recv_timeout(Duration::from_secs(10))
                .unwrap_or_else(|_| {
                    panic!("exporter never connected (JSONL={jsonl}); export runtime not driven")
                });

            let _ = accept.join(); // let the helper thread finish
        }
    }

    #[test]
    fn otlp_sync_init_connects_subprocess() {
        // When run by a normal `cargo test`, OTEL_EXPORT_ENABLED isn't set → do nothing.
        // The parent sets it, so only then do we run the real body.
        if std::env::var("OTEL_EXPORT_ENABLED").is_err() {
            return;
        }

        assert!(
            tokio::runtime::Handle::try_current().is_err(),
            "subprocess must run with no ambient Tokio runtime",
        );

        init(); // real global init → setup_logging → otel_runtime_handle

        // Emit real span + log data. Close the span (drop the guard) BEFORE the
        // wait below: a span is only exported when it ends, so an open span would
        // leave the batch trace exporter with nothing to flush in the window.
        {
            let _span = tracing::info_span!("otlp_sync_smoke").entered();
            tracing::info!("otlp sync-init smoke log");
        }

        // Give the batch exporter's scheduled flush time to fire and connect.
        std::thread::sleep(std::time::Duration::from_secs(2));
    }

    // Test functions at different log levels for filtering tests
    #[tracing::instrument(level = "debug", skip_all)]
    async fn debug_level_span() {
        tracing::debug!("inside debug span");
    }

    #[tracing::instrument(level = "info", skip_all)]
    async fn info_level_span() {
        tracing::info!("inside info span");
    }

    #[tracing::instrument(level = "warn", skip_all)]
    async fn warn_level_span() {
        tracing::warn!("inside warn span");
    }

    // Span from a different target - should be FILTERED OUT at info level
    // because the filter is warn,dynamo_runtime::logging::tests=debug
    #[tracing::instrument(level = "info", target = "other_module", skip_all)]
    async fn other_target_info_span() {
        tracing::info!(target: "other_module", "inside other target span");
    }

    /// Headers must reach the gRPC exporters. `opentelemetry-otlp` reads
    /// OTEL_EXPORTER_OTLP_HEADERS only on its HTTP path, and Dynamo defaults to
    /// gRPC, so without explicit metadata an authenticated collector rejects
    /// every span and log while the variable looks configured.
    #[test]
    fn otlp_headers_reach_the_grpc_exporters() {
        temp_env::with_vars(
            [
                (
                    env_logging::otlp::OTEL_EXPORTER_OTLP_HEADERS,
                    Some("authorization=Bearer abc=="),
                ),
                (env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_HEADERS, None),
            ],
            || {
                let md = otlp_metadata_for(env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_HEADERS);
                assert_eq!(
                    md.get("authorization").map(|v| v.to_str().unwrap()),
                    Some("Bearer abc==")
                );
            },
        );

        // Signal-specific replaces the generic set rather than merging.
        temp_env::with_vars(
            [
                (
                    env_logging::otlp::OTEL_EXPORTER_OTLP_HEADERS,
                    Some("generic=1"),
                ),
                (
                    env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_HEADERS,
                    Some("specific=2"),
                ),
            ],
            || {
                let md = otlp_metadata_for(env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_HEADERS);
                assert!(md.get("generic").is_none(), "generic should not be merged");
                assert_eq!(md.get("specific").map(|v| v.to_str().unwrap()), Some("2"));
            },
        );
    }

    #[test]
    fn test_readable_console_with_otel_export() {
        use std::process::Command;

        let output = Command::new("cargo")
            .args([
                "test",
                "-p",
                "dynamo-runtime",
                "logging::tests::test_readable_console_with_otel_export_subprocess",
                "--",
                "--exact",
                "--nocapture",
            ])
            .env("DYN_TEST_LOGGING_READABLE_OTEL", "1")
            .env("DYN_LOGGING_CONSOLE_FORMAT", "readable")
            .env("DYN_LOGGING_JSONL", "1")
            .env("OTEL_EXPORT_ENABLED", "1")
            .env("DYN_LOG", "info")
            .env("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", DEFAULT_OTLP_ENDPOINT)
            .env("OTEL_EXPORTER_OTLP_LOGS_ENDPOINT", DEFAULT_OTLP_ENDPOINT)
            .output()
            .expect("Failed to execute subprocess test");

        if !output.status.success() {
            eprintln!(
                "=== STDOUT ===\n{}",
                String::from_utf8_lossy(&output.stdout)
            );
            eprintln!(
                "=== STDERR ===\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }

        assert!(
            output.status.success(),
            "Subprocess test failed with exit code: {:?}",
            output.status.code()
        );
    }

    #[tokio::test]
    async fn test_readable_console_with_otel_export_subprocess() -> Result<()> {
        if std::env::var("DYN_TEST_LOGGING_READABLE_OTEL").is_err() {
            return Ok(());
        }

        let tmp_file = NamedTempFile::new().unwrap();
        let file_name = tmp_file.path().to_str().unwrap();
        let guard = StderrOverride::from_file(file_name)?;
        init();
        tracing::info!("readable console with otel marker");
        drop(guard);

        let content = std::fs::read_to_string(file_name)?;
        assert!(
            content.contains("OpenTelemetry OTLP export enabled"),
            "expected OTLP init log in captured stderr, got: {content}"
        );
        assert!(
            content.contains("readable console with otel marker"),
            "expected marker log in captured stderr, got: {content}"
        );

        for line in content.lines().filter(|line| !line.trim().is_empty()) {
            assert!(
                serde_json::from_str::<Value>(line).is_err(),
                "expected readable log line, got JSON: {line}"
            );
        }

        Ok(())
    }

    #[test]
    fn test_tokio_console_respects_console_format() {
        use std::process::Command;

        let output = Command::new("cargo")
            .args([
                "test",
                "-p",
                "dynamo-runtime",
                "--features",
                "tokio-console",
                "logging::tests::test_tokio_console_respects_console_format_subprocess",
                "--",
                "--exact",
                "--nocapture",
            ])
            .env("DYN_TEST_LOGGING_TOKIO_CONSOLE_JSONL", "1")
            .env("DYN_LOGGING_CONSOLE_FORMAT", "jsonl")
            .env_remove("DYN_LOGGING_JSONL")
            .env_remove("OTEL_EXPORT_ENABLED")
            .env("DYN_LOG", "info")
            .output()
            .expect("Failed to execute subprocess test");

        if !output.status.success() {
            eprintln!(
                "=== STDOUT ===\n{}",
                String::from_utf8_lossy(&output.stdout)
            );
            eprintln!(
                "=== STDERR ===\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }

        assert!(
            output.status.success(),
            "Subprocess test failed with exit code: {:?}",
            output.status.code()
        );
    }

    #[tokio::test]
    async fn test_tokio_console_respects_console_format_subprocess() -> Result<()> {
        if std::env::var("DYN_TEST_LOGGING_TOKIO_CONSOLE_JSONL").is_err() {
            return Ok(());
        }

        let tmp_file = NamedTempFile::new().unwrap();
        let file_name = tmp_file.path().to_str().unwrap();
        let guard = StderrOverride::from_file(file_name)?;
        init();
        tracing::info!("tokio console jsonl marker");
        drop(guard);

        let content = std::fs::read_to_string(file_name)?;
        let marker_line = content
            .lines()
            .find(|line| line.contains("tokio console jsonl marker"))
            .unwrap_or_else(|| panic!("expected marker log in captured stderr, got: {content}"));
        serde_json::from_str::<Value>(marker_line)
            .unwrap_or_else(|error| panic!("expected JSONL marker, got '{marker_line}': {error}"));

        Ok(())
    }

    #[test]
    fn test_readable_console_preserves_legacy_trace_context() {
        use std::process::Command;

        let output = Command::new("cargo")
            .args([
                "test",
                "-p",
                "dynamo-runtime",
                "logging::tests::test_readable_console_preserves_legacy_trace_context_subprocess",
                "--",
                "--exact",
                "--nocapture",
            ])
            .env("DYN_TEST_LOGGING_READABLE_LEGACY_TRACE", "1")
            .env("DYN_LOGGING_CONSOLE_FORMAT", "readable")
            .env("DYN_LOGGING_JSONL", "1")
            .env_remove("OTEL_EXPORT_ENABLED")
            .env("DYN_LOG", "info")
            .output()
            .expect("Failed to execute subprocess test");

        if !output.status.success() {
            eprintln!(
                "=== STDOUT ===\n{}",
                String::from_utf8_lossy(&output.stdout)
            );
            eprintln!(
                "=== STDERR ===\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }

        assert!(
            output.status.success(),
            "Subprocess test failed with exit code: {:?}",
            output.status.code()
        );
    }

    #[tokio::test]
    async fn test_readable_console_preserves_legacy_trace_context_subprocess() -> Result<()> {
        if std::env::var("DYN_TEST_LOGGING_READABLE_LEGACY_TRACE").is_err() {
            return Ok(());
        }

        let tmp_file = NamedTempFile::new().unwrap();
        let file_name = tmp_file.path().to_str().unwrap();
        let guard = StderrOverride::from_file(file_name)?;
        init();

        let span = tracing::info_span!("legacy_trace_context");
        let trace_context = span.in_scope(get_distributed_tracing_context);
        assert!(
            trace_context.is_some(),
            "legacy DYN_LOGGING_JSONL should keep local trace context enabled"
        );

        let mut headers = HashMap::new();
        span.in_scope(|| inject_trace_headers_into_map(&mut headers));
        assert!(
            headers.contains_key("traceparent"),
            "legacy trace context should remain available for propagation"
        );

        tracing::info!("readable console with legacy trace marker");
        drop(guard);

        let content = std::fs::read_to_string(file_name)?;
        assert!(
            content.contains("readable console with legacy trace marker"),
            "expected marker log in captured stderr, got: {content}"
        );
        for line in content.lines().filter(|line| !line.trim().is_empty()) {
            assert!(
                serde_json::from_str::<Value>(line).is_err(),
                "expected readable log line, got JSON: {line}"
            );
        }

        Ok(())
    }

    /// Comprehensive test for span events covering:
    /// - SPAN_FIRST_ENTRY and SPAN_CLOSED event emission
    /// - Trace context (trace_id, span_id) in span events
    /// - Timing information in SPAN_CLOSED events
    /// - Level-based filtering (positive: allowed levels pass, negative: filtered levels blocked)
    /// - Target-based filtering (spans from allowed targets pass even at lower levels)
    ///
    /// This test runs in a subprocess to ensure logging is initialized with our specific
    /// filter settings (DYN_LOG=warn,dynamo_runtime::logging::tests=debug), avoiding
    /// interference from other tests that may have initialized logging first.
    #[test]
    fn test_span_events() {
        use std::process::Command;

        // Run cargo test for the subprocess test with specific env vars
        let output = Command::new("cargo")
            .args([
                "test",
                "-p",
                "dynamo-runtime",
                "logging::tests::test_span_events_subprocess",
                "--",
                "--exact",
                "--nocapture",
            ])
            .env("DYN_LOGGING_CONSOLE_FORMAT", "jsonl")
            .env("DYN_LOGGING_JSONL", "1")
            .env("DYN_LOGGING_SPAN_EVENTS", "1")
            .env("DYN_LOG", "warn,dynamo_runtime::logging::tests=debug")
            .output()
            .expect("Failed to execute subprocess test");

        // Print output for debugging
        if !output.status.success() {
            eprintln!(
                "=== STDOUT ===\n{}",
                String::from_utf8_lossy(&output.stdout)
            );
            eprintln!(
                "=== STDERR ===\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }

        assert!(
            output.status.success(),
            "Subprocess test failed with exit code: {:?}",
            output.status.code()
        );
    }

    /// Subprocess test that performs the actual span event validation.
    /// This is called by test_span_events in a separate process with controlled env vars.
    #[tokio::test]
    async fn test_span_events_subprocess() -> Result<()> {
        // Skip if not running as subprocess (env vars not set)
        if std::env::var("DYN_LOGGING_SPAN_EVENTS").is_err() {
            return Ok(());
        }

        let tmp_file = NamedTempFile::new().unwrap();
        let file_name = tmp_file.path().to_str().unwrap();
        let guard = StderrOverride::from_file(file_name)?;
        init();

        // Trace context without OTLP export must keep levels below `DYN_LOG` disabled.
        assert!(!tracing::enabled!(tracing::Level::TRACE));

        // Run parent/child/grandchild spans (all INFO level by default)
        parent().await;

        // Run spans at explicit levels from our test module
        debug_level_span().await;
        info_level_span().await;
        warn_level_span().await;

        // Run span from different target (should be filtered out)
        other_target_info_span().await;

        drop(guard);

        let lines = load_log(file_name)?;

        // Helper to check if a span event exists
        let has_span_event = |msg: &str, span_name: &str| {
            lines.iter().any(|log| {
                log.get("message").and_then(|v| v.as_str()) == Some(msg)
                    && log.get("span_name").and_then(|v| v.as_str()) == Some(span_name)
            })
        };

        // Helper to get span events
        let get_span_events = |msg: &str| -> Vec<&serde_json::Value> {
            lines
                .iter()
                .filter(|log| log.get("message").and_then(|v| v.as_str()) == Some(msg))
                .collect()
        };

        // === Test 1: SPAN_FIRST_ENTRY events have required fields ===
        let span_created_events = get_span_events("SPAN_FIRST_ENTRY");
        for event in &span_created_events {
            // Must have span_name
            assert!(
                event.get("span_name").is_some(),
                "SPAN_FIRST_ENTRY must have span_name"
            );
            // Must have valid trace_id (format check)
            let trace_id = event
                .get("trace_id")
                .and_then(|v| v.as_str())
                .expect("SPAN_FIRST_ENTRY must have trace_id");
            assert!(
                trace_id.len() == 32 && trace_id.chars().all(|c| c.is_ascii_hexdigit()),
                "SPAN_FIRST_ENTRY must have valid trace_id format"
            );
            // Must have valid span_id
            let span_id = event
                .get("span_id")
                .and_then(|v| v.as_str())
                .expect("SPAN_FIRST_ENTRY must have span_id");
            assert!(
                is_valid_span_id(span_id),
                "SPAN_FIRST_ENTRY must have valid span_id"
            );
        }

        // === Test 2: SPAN_CLOSED events have timing info ===
        let span_closed_events = get_span_events("SPAN_CLOSED");
        for event in &span_closed_events {
            assert!(
                event.get("span_name").is_some(),
                "SPAN_CLOSED must have span_name"
            );
            assert!(
                event.get("time.busy_us").is_some()
                    || event.get("time.idle_us").is_some()
                    || event.get("time.duration_us").is_some(),
                "SPAN_CLOSED must have timing information"
            );
            // Must have valid trace_id
            let trace_id = event
                .get("trace_id")
                .and_then(|v| v.as_str())
                .expect("SPAN_CLOSED must have trace_id");
            assert!(
                trace_id.len() == 32 && trace_id.chars().all(|c| c.is_ascii_hexdigit()),
                "SPAN_CLOSED must have valid trace_id format"
            );
        }

        // === Test 3: Target-based filtering (positive) ===
        // Spans from dynamo_runtime::logging::tests should pass at ALL levels
        // because the target is allowed at debug level
        assert!(
            has_span_event("SPAN_FIRST_ENTRY", "debug_level_span"),
            "DEBUG span from allowed target MUST pass (target=debug filter)"
        );
        assert!(
            has_span_event("SPAN_FIRST_ENTRY", "info_level_span"),
            "INFO span from allowed target MUST pass (target=debug filter)"
        );
        assert!(
            has_span_event("SPAN_FIRST_ENTRY", "warn_level_span"),
            "WARN span from allowed target MUST pass (target=debug filter)"
        );

        // parent/child/grandchild are INFO level from allowed target - should pass
        assert!(
            has_span_event("SPAN_FIRST_ENTRY", "parent"),
            "parent span (INFO) from allowed target MUST pass"
        );
        assert!(
            has_span_event("SPAN_FIRST_ENTRY", "child"),
            "child span (INFO) from allowed target MUST pass"
        );
        assert!(
            has_span_event("SPAN_FIRST_ENTRY", "grandchild"),
            "grandchild span (INFO) from allowed target MUST pass"
        );

        // === Test 4: Level-based filtering (negative) ===
        // Verify spans from OTHER targets at debug/info level are filtered out
        assert!(
            !has_span_event("SPAN_FIRST_ENTRY", "other_target_info_span"),
            "INFO span from non-allowed target (other_module) MUST be filtered out"
        );

        // Also verify no spans from other targets appear at debug/info level
        for event in &span_created_events {
            let target = event.get("target").and_then(|v| v.as_str()).unwrap_or("");
            let level = event.get("level").and_then(|v| v.as_str()).unwrap_or("");

            // If level is DEBUG or INFO, target must be our test module
            if level == "DEBUG" || level == "INFO" {
                assert!(
                    target.contains("dynamo_runtime::logging::tests"),
                    "DEBUG/INFO span must be from allowed target, got target={target}"
                );
            }
        }

        Ok(())
    }

    // ---------- OTLP TLS ----------

    fn write_temp_pem(name: &str, body: &str) -> tempfile::NamedTempFile {
        use std::io::Write as _;
        let mut file = tempfile::Builder::new()
            .prefix(name)
            .suffix(".pem")
            .tempfile()
            .unwrap();
        file.write_all(body.as_bytes()).unwrap();
        file.flush().unwrap();
        file
    }

    fn self_signed_pem() -> (String, String) {
        let key_pair = rcgen::KeyPair::generate().unwrap();
        let cert = rcgen::CertificateParams::new(vec!["localhost".to_string()])
            .unwrap()
            .self_signed(&key_pair)
            .unwrap();
        (cert.pem(), key_pair.serialize_pem())
    }

    /// Run `f` with all OTLP TLS and timeout env vars cleared. Each test then
    /// sets only the variables it cares about and avoids leaking state across tests.
    fn with_otlp_tls_env<F, R>(sets: &[(&'static str, Option<String>)], f: F) -> R
    where
        F: FnOnce() -> R,
    {
        use env_logging::otlp as e;
        let all: [&'static str; 12] = [
            e::OTEL_EXPORTER_OTLP_CERTIFICATE,
            e::OTEL_EXPORTER_OTLP_TRACES_CERTIFICATE,
            e::OTEL_EXPORTER_OTLP_LOGS_CERTIFICATE,
            e::OTEL_EXPORTER_OTLP_CLIENT_CERTIFICATE,
            e::OTEL_EXPORTER_OTLP_TRACES_CLIENT_CERTIFICATE,
            e::OTEL_EXPORTER_OTLP_LOGS_CLIENT_CERTIFICATE,
            e::OTEL_EXPORTER_OTLP_CLIENT_KEY,
            e::OTEL_EXPORTER_OTLP_TRACES_CLIENT_KEY,
            e::OTEL_EXPORTER_OTLP_LOGS_CLIENT_KEY,
            e::OTEL_EXPORTER_OTLP_TIMEOUT,
            e::OTEL_EXPORTER_OTLP_TRACES_TIMEOUT,
            e::OTEL_EXPORTER_OTLP_LOGS_TIMEOUT,
        ];
        let vars: Vec<(&'static str, Option<String>)> = all
            .into_iter()
            .map(|name| {
                let value = sets
                    .iter()
                    .find(|(k, _)| *k == name)
                    .and_then(|(_, v)| v.clone());
                (name, value)
            })
            .collect();
        temp_env::with_vars(vars, f)
    }

    async fn export_empty_spans(
        exporter: &opentelemetry_otlp::SpanExporter,
    ) -> opentelemetry_sdk::error::OTelSdkResult {
        opentelemetry_sdk::trace::SpanExporter::export(exporter, Vec::new()).await
    }

    #[test]
    fn otlp_plaintext_exporters_ignore_invalid_tls_material() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let _runtime_guard = runtime.enter();
        let (cert_pem, _) = self_signed_pem();
        let cert = write_temp_pem("dynamo-otlp-unused-client-cert", &cert_pem);
        with_otlp_tls_env(
            &[
                (
                    env_logging::otlp::OTEL_EXPORTER_OTLP_CERTIFICATE,
                    Some("/nonexistent/dynamo-otlp-ca.pem".to_string()),
                ),
                (
                    env_logging::otlp::OTEL_EXPORTER_OTLP_CLIENT_CERTIFICATE,
                    Some(cert.path().to_string_lossy().into_owned()),
                ),
            ],
            || {
                for protocol in [OtlpProtocol::Grpc, OtlpProtocol::HttpProtobuf] {
                    build_span_exporter(protocol, "http://localhost:4317").unwrap_or_else(
                        |error| panic!("plaintext {protocol:?} trace exporter disabled: {error}"),
                    );
                    build_log_exporter(protocol, "http://localhost:4317").unwrap_or_else(|error| {
                        panic!("plaintext {protocol:?} log exporter disabled: {error}")
                    });
                }
            },
        );
    }

    #[test]
    fn otlp_tls_detection_requires_exact_https_scheme() {
        for (endpoint, expected) in [
            ("https://collector:4317", true),
            ("HTTPS://collector:4317", true),
            ("  https://collector:4317", true),
            ("http://collector:4317", false),
            ("https-collector:4317", false),
            ("httpsx://collector:4317", false),
            ("https:/collector:4317", false),
        ] {
            assert_eq!(is_https_endpoint(endpoint), expected, "endpoint={endpoint}");
        }
    }

    #[test]
    fn otlp_timeout_invalid_signal_falls_back_to_generic() {
        with_otlp_tls_env(
            &[
                (
                    env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_TIMEOUT,
                    Some("not-a-duration".to_string()),
                ),
                (
                    env_logging::otlp::OTEL_EXPORTER_OTLP_TIMEOUT,
                    Some("25".to_string()),
                ),
            ],
            || {
                assert_eq!(
                    otlp_timeout(env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_TIMEOUT),
                    Duration::from_millis(25)
                );
            },
        );
    }

    #[test]
    fn otlp_root_store_loads_native_file_and_dir_and_custom_ca() {
        use dynamo_transports::tls_utils::test_certs::mtls_chain;

        let (file_ca, ..) = mtls_chain();
        let (dir_ca, ..) = mtls_chain();
        let (custom_ca, ..) = mtls_chain();
        let native_dir = tempfile::tempdir().unwrap();
        std::fs::copy(dir_ca.path(), native_dir.path().join("ca.pem")).unwrap();
        let custom = (
            custom_ca.path().to_path_buf(),
            std::fs::read(custom_ca.path()).unwrap(),
        );

        temp_env::with_vars(
            [
                ("SSL_CERT_FILE", Some(file_ca.path().as_os_str())),
                ("SSL_CERT_DIR", Some(native_dir.path().as_os_str())),
            ],
            || {
                let roots = otlp_root_store(Some(&custom)).unwrap();
                assert_eq!(
                    roots.len(),
                    3,
                    "expected CA from SSL_CERT_FILE, SSL_CERT_DIR, and the custom OTLP CA"
                );
            },
        );
    }

    #[test]
    fn otlp_root_store_falls_back_to_webpki_when_native_store_is_empty() {
        let empty_file = tempfile::NamedTempFile::new().unwrap();
        let empty_dir = tempfile::tempdir().unwrap();
        temp_env::with_vars(
            [
                ("SSL_CERT_FILE", Some(empty_file.path().as_os_str())),
                ("SSL_CERT_DIR", Some(empty_dir.path().as_os_str())),
            ],
            || {
                let roots = otlp_root_store(None).unwrap();
                assert_eq!(roots.len(), webpki_roots::TLS_SERVER_ROOTS.len());
            },
        );
    }

    #[tokio::test]
    async fn otlp_grpc_tls_handshake_honors_signal_timeout() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let (accepted_tx, accepted_rx) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(async move {
            let (_socket, _) = listener.accept().await.unwrap();
            let _ = accepted_tx.send(());
            tokio::time::sleep(Duration::from_secs(30)).await;
        });
        let endpoint = format!("https://localhost:{port}");
        let exporter = with_otlp_tls_env(
            &[(
                env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_TIMEOUT,
                Some("100".to_string()),
            )],
            || build_span_exporter(OtlpProtocol::Grpc, &endpoint),
        )
        .unwrap();

        let started = Instant::now();
        let result =
            tokio::time::timeout(Duration::from_secs(2), export_empty_spans(&exporter)).await;
        server.abort();
        assert!(
            accepted_rx.await.is_ok(),
            "test listener never received the gRPC TLS handshake"
        );
        let error = result
            .expect("stalled gRPC TLS handshake ignored the 100ms signal timeout")
            .unwrap_err();
        assert!(
            started.elapsed() >= Duration::from_millis(80),
            "stalled gRPC TLS handshake failed immediately: {error}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn otlp_http_export_uses_custom_ca_and_client_identity() {
        use dynamo_transports::tls_utils::test_certs::mtls_chain;
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

        let (ca, server_cert, server_key, client_cert, client_key) = mtls_chain();
        let server_config = dynamo_transports::tls_utils::server_tls_config(
            server_cert.path(),
            server_key.path(),
            Some(ca.path()),
        )
        .unwrap();
        let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(server_config));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            let (tcp, _) = listener.accept().await.unwrap();
            let mut tls = acceptor.accept(tcp).await.expect("mTLS server handshake");
            let mut request = Vec::new();
            let mut chunk = [0u8; 1024];
            while !request.windows(4).any(|window| window == b"\r\n\r\n") {
                let count = tls.read(&mut chunk).await.unwrap();
                assert!(count > 0, "connection closed before HTTP headers");
                request.extend_from_slice(&chunk[..count]);
                assert!(request.len() < 64 * 1024, "unbounded HTTP headers");
            }
            tls.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                .await
                .unwrap();
            tls.flush().await.unwrap();
            String::from_utf8(request).unwrap()
        });

        let endpoint = format!("https://localhost:{port}/v1/traces");
        let exporter = with_otlp_tls_env(
            &[
                (
                    env_logging::otlp::OTEL_EXPORTER_OTLP_CERTIFICATE,
                    Some(ca.path().to_string_lossy().into_owned()),
                ),
                (
                    env_logging::otlp::OTEL_EXPORTER_OTLP_CLIENT_CERTIFICATE,
                    Some(client_cert.path().to_string_lossy().into_owned()),
                ),
                (
                    env_logging::otlp::OTEL_EXPORTER_OTLP_CLIENT_KEY,
                    Some(client_key.path().to_string_lossy().into_owned()),
                ),
                (
                    env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_TIMEOUT,
                    Some("5000".to_string()),
                ),
            ],
            || build_span_exporter(OtlpProtocol::HttpProtobuf, &endpoint),
        )
        .unwrap();

        let worker =
            std::thread::spawn(move || futures::executor::block_on(export_empty_spans(&exporter)));
        let (result_tx, result_rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = result_tx.send(worker.join().unwrap());
        });
        result_rx
            .recv_timeout(Duration::from_secs(7))
            .expect("HTTP export did not complete within 7 seconds")
            .unwrap();
        let request = tokio::time::timeout(Duration::from_secs(7), server)
            .await
            .expect("mTLS server did not receive an HTTP request within 7 seconds")
            .unwrap();
        assert!(
            request.starts_with("POST /v1/traces HTTP/1.1\r\n"),
            "unexpected OTLP HTTP request: {request:?}"
        );
    }

    async fn http_status(
        client: reqwest::blocking::Client,
        url: String,
    ) -> reqwest::Result<reqwest::StatusCode> {
        let (tx, rx) = tokio::sync::oneshot::channel();
        std::thread::Builder::new()
            .name("otlp-test-http-request".to_string())
            .spawn(move || {
                let _ = tx.send(client.get(url).send().map(|response| response.status()));
            })
            .unwrap();
        rx.await.unwrap()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn otlp_http_client_presents_rotated_identity() {
        use dynamo_transports::tls_utils::test_certs::mtls_chain;
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

        let (ca, server_cert, server_key, client_cert, client_key) = mtls_chain();
        let (rotated_ca, _, _, rotated_cert, rotated_key) = mtls_chain();
        let client_ca = write_temp_pem(
            "dynamo-otlp-client-cas",
            &format!(
                "{}\n{}",
                std::fs::read_to_string(ca.path()).unwrap(),
                std::fs::read_to_string(rotated_ca.path()).unwrap()
            ),
        );
        let mut server_config = dynamo_transports::tls_utils::server_tls_config(
            server_cert.path(),
            server_key.path(),
            Some(client_ca.path()),
        )
        .unwrap();
        server_config.session_storage = Arc::new(rustls::server::NoServerSessionStorage {});
        server_config.send_tls13_tickets = 0;
        let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(server_config));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            let mut presented = Vec::new();
            for _ in 0..2 {
                let (tcp, _) = listener.accept().await.unwrap();
                let mut tls = acceptor.accept(tcp).await.expect("mTLS server handshake");
                presented.push(
                    tls.get_ref()
                        .1
                        .peer_certificates()
                        .and_then(|certs| certs.first())
                        .map(|cert| cert.as_ref().to_vec())
                        .expect("client certificate required"),
                );
                let mut request = Vec::new();
                let mut chunk = [0u8; 1024];
                while !request.windows(4).any(|window| window == b"\r\n\r\n") {
                    let count = tls.read(&mut chunk).await.unwrap();
                    assert!(count > 0, "connection closed before HTTP headers");
                    request.extend_from_slice(&chunk[..count]);
                }
                tls.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                    .await
                    .unwrap();
                tls.flush().await.unwrap();
            }
            presented
        });

        let original_der = parse_pem_certs(
            client_cert.path(),
            &std::fs::read(client_cert.path()).unwrap(),
        )
        .unwrap()[0]
            .as_ref()
            .to_vec();
        let rotated_der = parse_pem_certs(
            rotated_cert.path(),
            &std::fs::read(rotated_cert.path()).unwrap(),
        )
        .unwrap()[0]
            .as_ref()
            .to_vec();
        let material = OtlpTlsMaterial {
            ca: Some((ca.path().to_path_buf(), std::fs::read(ca.path()).unwrap())),
            client_identity: Some(Arc::new(
                dynamo_transports::tls_utils::ReloadingCertifiedKey::new(
                    client_cert.path(),
                    client_key.path(),
                )
                .unwrap(),
            )),
        };
        let client = build_otlp_http_client(&material, Duration::from_secs(2)).unwrap();
        let url = format!("https://localhost:{port}/");
        assert_eq!(
            http_status(client.clone(), url.clone()).await.unwrap(),
            reqwest::StatusCode::OK
        );

        std::fs::write(
            client_cert.path(),
            std::fs::read(rotated_cert.path()).unwrap(),
        )
        .unwrap();
        std::fs::write(
            client_key.path(),
            std::fs::read(rotated_key.path()).unwrap(),
        )
        .unwrap();
        material
            .client_identity
            .as_ref()
            .unwrap()
            .reload_now()
            .unwrap();
        assert_eq!(
            http_status(client, url).await.unwrap(),
            reqwest::StatusCode::OK
        );

        let presented = tokio::time::timeout(Duration::from_secs(5), server)
            .await
            .expect("certificate exchange did not finish")
            .unwrap();
        assert_eq!(presented[0], original_der);
        assert_eq!(presented[1], rotated_der);
    }

    struct CountingTraceService(Arc<std::sync::atomic::AtomicUsize>);

    #[tonic::async_trait]
    impl opentelemetry_proto::tonic::collector::trace::v1::trace_service_server::TraceService
        for CountingTraceService
    {
        async fn export(
            &self,
            _request: tonic::Request<
                opentelemetry_proto::tonic::collector::trace::v1::ExportTraceServiceRequest,
            >,
        ) -> Result<
            tonic::Response<
                opentelemetry_proto::tonic::collector::trace::v1::ExportTraceServiceResponse,
            >,
            tonic::Status,
        > {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(tonic::Response::new(
                opentelemetry_proto::tonic::collector::trace::v1::ExportTraceServiceResponse {
                    partial_success: None,
                },
            ))
        }
    }

    #[tokio::test]
    async fn otlp_grpc_export_succeeds_against_mtls_collector() {
        use dynamo_transports::tls_utils::test_certs::mtls_chain;
        use opentelemetry_proto::tonic::collector::trace::v1::trace_service_server::TraceServiceServer;

        let (ca, server_cert, server_key, client_cert, client_key) = mtls_chain();
        let mut server_config = dynamo_transports::tls_utils::server_tls_config(
            server_cert.path(),
            server_key.path(),
            Some(ca.path()),
        )
        .unwrap();
        server_config.alpn_protocols = vec![b"h2".to_vec()];
        let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(server_config));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let requests = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let service = CountingTraceService(requests.clone());
        let incoming = async_stream::stream! {
            let (tcp, _) = listener.accept().await.unwrap();
            let tls = acceptor.accept(tcp).await.expect("mTLS server handshake");
            yield Ok::<_, std::io::Error>(tls);
        };
        let server = tokio::spawn(async move {
            tonic::transport::Server::builder()
                .add_service(TraceServiceServer::new(service))
                .serve_with_incoming(incoming)
                .await
                .unwrap();
        });

        let endpoint = format!("https://localhost:{port}");
        let exporter = with_otlp_tls_env(
            &[
                (
                    env_logging::otlp::OTEL_EXPORTER_OTLP_CERTIFICATE,
                    Some(ca.path().to_string_lossy().into_owned()),
                ),
                (
                    env_logging::otlp::OTEL_EXPORTER_OTLP_CLIENT_CERTIFICATE,
                    Some(client_cert.path().to_string_lossy().into_owned()),
                ),
                (
                    env_logging::otlp::OTEL_EXPORTER_OTLP_CLIENT_KEY,
                    Some(client_key.path().to_string_lossy().into_owned()),
                ),
                (
                    env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_TIMEOUT,
                    Some("2000".to_string()),
                ),
            ],
            || build_span_exporter(OtlpProtocol::Grpc, &endpoint),
        )
        .unwrap();

        tokio::time::timeout(Duration::from_secs(5), export_empty_spans(&exporter))
            .await
            .expect("gRPC mTLS export timed out")
            .unwrap();
        assert_eq!(requests.load(Ordering::SeqCst), 1);
        server.abort();
    }

    #[test]
    fn otlp_tls_material_defaults_to_none_when_env_unset() {
        with_otlp_tls_env(&[], || {
            let traces = otlp_tls_material_for(
                env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_CERTIFICATE,
                env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_CLIENT_CERTIFICATE,
                env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_CLIENT_KEY,
            )
            .unwrap();
            assert!(traces.ca.is_none());
            assert!(traces.client_identity.is_none());
        });
    }

    #[test]
    fn otlp_tls_signal_specific_ca_overrides_generic() {
        let (generic_pem, _) = self_signed_pem();
        let (specific_pem, _) = self_signed_pem();
        let generic = write_temp_pem("dynamo-otlp-ca-generic", &generic_pem);
        let specific = write_temp_pem("dynamo-otlp-ca-traces", &specific_pem);
        with_otlp_tls_env(
            &[
                (
                    env_logging::otlp::OTEL_EXPORTER_OTLP_CERTIFICATE,
                    Some(generic.path().to_string_lossy().into_owned()),
                ),
                (
                    env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_CERTIFICATE,
                    Some(specific.path().to_string_lossy().into_owned()),
                ),
            ],
            || {
                let traces = otlp_tls_material_for(
                    env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_CERTIFICATE,
                    env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_CLIENT_CERTIFICATE,
                    env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_CLIENT_KEY,
                )
                .unwrap();
                let logs = otlp_tls_material_for(
                    env_logging::otlp::OTEL_EXPORTER_OTLP_LOGS_CERTIFICATE,
                    env_logging::otlp::OTEL_EXPORTER_OTLP_LOGS_CLIENT_CERTIFICATE,
                    env_logging::otlp::OTEL_EXPORTER_OTLP_LOGS_CLIENT_KEY,
                )
                .unwrap();

                let generic_bytes = std::fs::read(generic.path()).unwrap();
                let specific_bytes = std::fs::read(specific.path()).unwrap();
                assert_eq!(
                    traces.ca.as_ref().map(|(_, bytes)| bytes.as_slice()),
                    Some(specific_bytes.as_slice())
                );
                assert_eq!(
                    logs.ca.as_ref().map(|(_, bytes)| bytes.as_slice()),
                    Some(generic_bytes.as_slice())
                );
            },
        );
    }

    #[test]
    fn otlp_tls_empty_signal_var_falls_back_to_generic() {
        // Deployment templates often leave a per-signal var as "" by default —
        // treat it as unset, not as "disable TLS for this signal".
        let (ca_pem, _) = self_signed_pem();
        let ca_file = write_temp_pem("dynamo-otlp-ca", &ca_pem);
        with_otlp_tls_env(
            &[
                (
                    env_logging::otlp::OTEL_EXPORTER_OTLP_CERTIFICATE,
                    Some(ca_file.path().to_string_lossy().into_owned()),
                ),
                (
                    env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_CERTIFICATE,
                    Some(String::new()),
                ),
            ],
            || {
                let traces = otlp_tls_material_for(
                    env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_CERTIFICATE,
                    env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_CLIENT_CERTIFICATE,
                    env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_CLIENT_KEY,
                )
                .unwrap();
                assert!(
                    traces.ca.is_some(),
                    "empty TRACES var should fall back to generic"
                );
            },
        );
    }

    #[test]
    fn otlp_tls_incomplete_identity_names_signal_variables() {
        use env_logging::otlp as e;

        let (cert_pem, _) = self_signed_pem();
        let cert_file = write_temp_pem("dynamo-otlp-cert", &cert_pem);
        for (env_name, certificate_var, key_var, expected) in [
            (
                e::OTEL_EXPORTER_OTLP_CLIENT_CERTIFICATE,
                e::OTEL_EXPORTER_OTLP_TRACES_CLIENT_CERTIFICATE,
                e::OTEL_EXPORTER_OTLP_TRACES_CLIENT_KEY,
                "OTEL_EXPORTER_OTLP_TRACES_CLIENT",
            ),
            (
                e::OTEL_EXPORTER_OTLP_TRACES_CLIENT_CERTIFICATE,
                e::OTEL_EXPORTER_OTLP_TRACES_CLIENT_CERTIFICATE,
                e::OTEL_EXPORTER_OTLP_TRACES_CLIENT_KEY,
                "OTEL_EXPORTER_OTLP_TRACES_CLIENT",
            ),
            (
                e::OTEL_EXPORTER_OTLP_LOGS_CLIENT_CERTIFICATE,
                e::OTEL_EXPORTER_OTLP_LOGS_CLIENT_CERTIFICATE,
                e::OTEL_EXPORTER_OTLP_LOGS_CLIENT_KEY,
                "OTEL_EXPORTER_OTLP_LOGS_CLIENT",
            ),
        ] {
            with_otlp_tls_env(
                &[(
                    env_name,
                    Some(cert_file.path().to_string_lossy().into_owned()),
                )],
                || {
                    let err = otlp_tls_material_for(certificate_var, certificate_var, key_var)
                        .unwrap_err();
                    let msg = format!("{err}");
                    assert!(
                        msg.contains(certificate_var) && msg.contains(key_var),
                        "error must name the resolved pair, got: {msg}"
                    );
                    assert!(msg.contains(expected), "unexpected signal in error: {msg}");
                },
            );
        }
    }

    #[test]
    fn otlp_tls_missing_ca_file_returns_read_error() {
        with_otlp_tls_env(
            &[(
                env_logging::otlp::OTEL_EXPORTER_OTLP_CERTIFICATE,
                Some("/nonexistent/path/to/ca.pem".to_string()),
            )],
            || {
                let err = otlp_tls_material_for(
                    env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_CERTIFICATE,
                    env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_CLIENT_CERTIFICATE,
                    env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_CLIENT_KEY,
                )
                .unwrap_err();
                let msg = format!("{err}");
                assert!(
                    msg.contains("/nonexistent/path/to/ca.pem"),
                    "error must include the offending path, got {msg}"
                );
            },
        );
    }

    #[test]
    fn otlp_tls_rejects_non_pem_ca_at_startup() {
        let bogus = write_temp_pem("dynamo-otlp-bogus", "this is not a PEM certificate\n");
        with_otlp_tls_env(
            &[(
                env_logging::otlp::OTEL_EXPORTER_OTLP_CERTIFICATE,
                Some(bogus.path().to_string_lossy().into_owned()),
            )],
            || {
                let err = otlp_tls_material_for(
                    env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_CERTIFICATE,
                    env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_CLIENT_CERTIFICATE,
                    env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_CLIENT_KEY,
                )
                .unwrap_err();
                let msg = format!("{err}");
                assert!(msg.contains("PEM"), "expect PEM parse error, got: {msg}");
            },
        );
    }

    #[test]
    fn otlp_tls_rejects_mismatched_client_cert_and_key() {
        let (cert_pem, _) = self_signed_pem();
        let (_, key_pem) = self_signed_pem();
        let cert = write_temp_pem("dynamo-otlp-cert", &cert_pem);
        let key = write_temp_pem("dynamo-otlp-key", &key_pem);
        with_otlp_tls_env(
            &[
                (
                    env_logging::otlp::OTEL_EXPORTER_OTLP_CLIENT_CERTIFICATE,
                    Some(cert.path().to_string_lossy().into_owned()),
                ),
                (
                    env_logging::otlp::OTEL_EXPORTER_OTLP_CLIENT_KEY,
                    Some(key.path().to_string_lossy().into_owned()),
                ),
            ],
            || {
                let err = otlp_tls_material_for(
                    env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_CERTIFICATE,
                    env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_CLIENT_CERTIFICATE,
                    env_logging::otlp::OTEL_EXPORTER_OTLP_TRACES_CLIENT_KEY,
                )
                .unwrap_err();
                let msg = format!("{err}");
                assert!(
                    msg.contains("do not match"),
                    "expect key-mismatch message, got: {msg}"
                );
            },
        );
    }
}
