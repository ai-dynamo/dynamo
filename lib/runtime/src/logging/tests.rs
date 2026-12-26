// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::otlp::DEFAULT_OTLP_ENDPOINT;
use anyhow::{Result, anyhow};
use chrono::{DateTime, Utc};
use jsonschema::{Draft, JSONSchema};
use opentelemetry_sdk::trace::SdkTracerProvider;
use serde_json::Value;
use std::fs::File;
use std::io::{BufRead, BufReader};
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
        log_filters: HashMap::from([("dynamo_runtime[request]".to_string(), "debug".to_string())]),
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
    let schema_json: Value = serde_json::from_str(LOG_LINE_SCHEMA).expect("schema parse failure");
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
