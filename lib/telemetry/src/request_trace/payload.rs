// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::http::HeaderMap;

use dynamo_frontend_protocols::openai::chat_completions::{
    NvCreateChatCompletionRequest, NvCreateChatCompletionResponse,
};

/// Context key for the allowlisted headers captured at the HTTP layer.
pub const HTTP_HEADERS_CONTEXT_KEY: &str = "request_trace.http.request.headers";

/// True when payload records are being captured and a header allowlist is set.
#[inline]
pub fn http_header_capture_active() -> bool {
    if !super::config::capture_enabled() {
        return false;
    }
    let policy = super::policy();
    policy.emit_request_payload_records() && !policy.http_header_capture_list.is_empty()
}

/// Collect the allowlisted request headers (case-insensitive, comma-joined on
/// repeats). `None` unless this request's payload is captured and the
/// allowlist is non-empty.
///
/// A capture entry ending in `*` matches every header name carrying that prefix, so a
/// gateway-injected family can be captured without enumerating it. Denylist entries take
/// the same syntax and subtract from whatever the capture list matched.
pub fn capture_http_headers(
    request_id: &str,
    headers: &HeaderMap,
) -> Option<BTreeMap<String, String>> {
    if !super::config::capture_enabled() {
        return None;
    }
    capture_http_headers_with_policy(super::policy(), request_id, headers)
}

fn capture_http_headers_with_policy(
    policy: &super::RequestTracePolicy,
    request_id: &str,
    headers: &HeaderMap,
) -> Option<BTreeMap<String, String>> {
    if policy.http_header_capture_list.is_empty() || !policy.should_capture_payload(request_id) {
        return None;
    }
    capture_http_headers_with_lists(
        headers,
        &policy.http_header_capture_list,
        &policy.http_header_deny_list,
    )
}

/// The one entry form that cannot be resolved by a direct name lookup.
fn is_prefix_pattern(entry: &str) -> bool {
    entry.len() > 1 && entry.ends_with('*')
}

/// Match one configured entry against a header name. Both sides are already lowercased.
fn entry_matches(entry: &str, name: &str) -> bool {
    match entry.strip_suffix('*') {
        // A zero-length prefix never matches, so an all-`*` entry cannot turn into
        // capture-all here. The deny list keeps such an entry and handles it in
        // `denied`; the capture list drops it when the list is parsed.
        Some(prefix) => !prefix.is_empty() && name.starts_with(prefix),
        None => entry == name,
    }
}

fn any_entry_matches(entries: &[String], name: &str) -> bool {
    entries.iter().any(|entry| entry_matches(entry, name))
}

/// True when every character is `*`. Only the deny list keeps such an entry, where it
/// means "deny everything"; the capture list drops it at config load.
fn is_star_sentinel(entry: &str) -> bool {
    !entry.is_empty() && entry.chars().all(|c| c == '*')
}

/// Deny entries match like capture entries, plus the all-`*` "deny everything" sentinel.
fn denied(deny_list: &[String], name: &str) -> bool {
    deny_list
        .iter()
        .any(|entry| is_star_sentinel(entry) || entry_matches(entry, name))
}

fn joined_values(headers: &HeaderMap, name: &str) -> Option<String> {
    let joined = headers
        .get_all(name)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .filter(|value| !value.is_empty())
        .collect::<Vec<_>>()
        .join(", ");
    (!joined.is_empty()).then_some(joined)
}

fn capture_http_headers_with_lists(
    headers: &HeaderMap,
    capture_list: &[String],
    deny_list: &[String],
) -> Option<BTreeMap<String, String>> {
    if capture_list.is_empty() {
        return None;
    }
    let mut out = BTreeMap::new();
    if capture_list.iter().any(|entry| is_prefix_pattern(entry)) {
        // A prefix entry has no single name to look up, so walk the request's headers
        // once. Keys come off the request, because that is where the matched name lives.
        for name in headers.keys() {
            let name = name.as_str();
            if !any_entry_matches(capture_list, name) || denied(deny_list, name) {
                continue;
            }
            if let Some(joined) = joined_values(headers, name) {
                out.insert(name.to_string(), joined);
            }
        }
    } else {
        for name in capture_list {
            if denied(deny_list, name) {
                continue;
            }
            if let Some(joined) = joined_values(headers, name.as_str()) {
                out.insert(name.clone(), joined);
            }
        }
    }
    (!out.is_empty()).then_some(out)
}

const DROP_UNSPECIFIED: &str = "unspecified";

pub(super) fn serialize_trace_request<S: serde::Serializer>(
    request: &Option<Arc<NvCreateChatCompletionRequest>>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    use serde::Serialize;

    #[derive(Serialize)]
    struct TraceRequest<'a> {
        #[serde(flatten)]
        request: &'a NvCreateChatCompletionRequest,
        #[serde(skip_serializing_if = "Option::is_none")]
        stop_token_ids: Option<&'a serde_json::Value>,
    }

    request
        .as_deref()
        .map(|request| TraceRequest {
            request,
            stop_token_ids: request.unsupported_fields.get("stop_token_ids"),
        })
        .serialize(serializer)
}

pub struct RequestPayloadHandle {
    requested_streaming: bool,
    request_id: String,
    model: String,
    response_model_override: Option<String>,
    event_time: SystemTime,
    request: Arc<NvCreateChatCompletionRequest>,
    http_request_headers: Option<Arc<BTreeMap<String, String>>>,
}

impl RequestPayloadHandle {
    pub fn streaming(&self) -> bool {
        self.requested_streaming
    }

    pub fn request_id(&self) -> &str {
        &self.request_id
    }

    fn apply_response_model_override(
        &self,
        response: &mut Option<Arc<NvCreateChatCompletionResponse>>,
    ) {
        if let (Some(response), Some(model)) = (response.as_mut(), &self.response_model_override) {
            Arc::make_mut(response).inner.model = model.clone();
        }
    }

    /// Consume the handle to publish one request payload record.
    /// Pass a `drop_reason` for a missing or partial response.
    pub fn emit(
        self,
        mut response: Option<Arc<NvCreateChatCompletionResponse>>,
        drop_reason: Option<String>,
    ) {
        let payload_complete = response.is_some() && drop_reason.is_none();
        let drop_reason = match (payload_complete, drop_reason) {
            (true, reason) => reason,
            (false, Some(reason)) => Some(reason),
            (false, None) => Some(DROP_UNSPECIFIED.to_string()),
        };
        self.apply_response_model_override(&mut response);
        super::record::emit_request_payload(
            super::RequestTracePayload {
                request_id: self.request_id,
                endpoint: "openai.chat_completion".to_string(),
                model: self.model,
                request: Some(self.request),
                response,
                http_request_headers: self.http_request_headers,
                payload_complete,
                payload_drop_reason: drop_reason,
            },
            unix_time_ms(self.event_time),
        );
    }
}

pub fn create_handle(
    req: &NvCreateChatCompletionRequest,
    request_id: &str,
    http_request_headers: Option<Arc<BTreeMap<String, String>>>,
) -> Option<RequestPayloadHandle> {
    create_handle_with_model_override(req, request_id, http_request_headers, None)
}

pub fn create_handle_with_model_override(
    req: &NvCreateChatCompletionRequest,
    request_id: &str,
    http_request_headers: Option<Arc<BTreeMap<String, String>>>,
    model_override: Option<&str>,
) -> Option<RequestPayloadHandle> {
    let policy = super::policy();
    // `capture_enabled()` is `policy.enabled && CAPTURE_ACTIVE`: it additionally
    // requires request trace initialization, so a stale payload handle cannot be
    // created before/after the request trace lifecycle.
    create_handle_with_policy(
        policy,
        super::config::capture_enabled(),
        req,
        request_id,
        http_request_headers,
        model_override,
    )
}

fn create_handle_with_policy(
    policy: &super::RequestTracePolicy,
    capture_enabled: bool,
    req: &NvCreateChatCompletionRequest,
    request_id: &str,
    http_request_headers: Option<Arc<BTreeMap<String, String>>>,
    model_override: Option<&str>,
) -> Option<RequestPayloadHandle> {
    // Decided before the request is cloned, so a request outside the sample costs one hash.
    create_handle_with_config(
        req,
        request_id,
        capture_enabled,
        policy.should_capture_payload(request_id),
        http_request_headers,
        model_override,
    )
}

fn unix_time_ms(time: SystemTime) -> u64 {
    time.duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis().min(u128::from(u64::MAX)) as u64)
        .unwrap_or(0)
}

fn create_handle_with_config(
    req: &NvCreateChatCompletionRequest,
    request_id: &str,
    enabled: bool,
    emit_request_payload: bool,
    http_request_headers: Option<Arc<BTreeMap<String, String>>>,
    model_override: Option<&str>,
) -> Option<RequestPayloadHandle> {
    if !enabled || !emit_request_payload {
        return None;
    }
    let requested_streaming = req.inner.stream.unwrap_or(false);
    let response_model_override = model_override.map(str::to_string);
    let model = response_model_override
        .as_deref()
        .unwrap_or(&req.inner.model)
        .to_string();
    let mut trace_request = req.clone();
    trace_request.inner.model = model.clone();
    if let Some(nvext) = trace_request.nvext.as_mut() {
        // Upload destinations contain capabilities and signed header values.
        nvext.metadata_upload = None;
    }

    Some(RequestPayloadHandle {
        requested_streaming,
        request_id: request_id.to_string(),
        model,
        response_model_override,
        // Snapshot ingress fields without upload capabilities, before stream/
        // usage overrides, and stamp arrival time on the producing thread.
        event_time: SystemTime::now(),
        request: Arc::new(trace_request),
        http_request_headers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::Arc;

    fn create_test_request(model: &str, store: bool) -> NvCreateChatCompletionRequest {
        let json = serde_json::json!({
            "model": model,
            "messages": [{"role": "user", "content": "test"}],
            "store": store
        });
        serde_json::from_value(json).expect("Failed to create test request")
    }

    fn create_test_response(content: &str) -> NvCreateChatCompletionResponse {
        let json = serde_json::json!({
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1234567890,
            "model": "test-model",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content
                },
                "finish_reason": "stop"
            }]
        });
        serde_json::from_value(json).expect("Failed to create test response")
    }

    #[test]
    fn request_payload_records_emit_even_when_store_is_false() {
        let request = create_test_request("test-model", false);
        let handle = create_handle_with_config(&request, "test-id", true, true, None, None);

        assert!(
            handle.is_some(),
            "request_payload records should create a handle even with store=false"
        );
    }

    fn payload_policy(ratio: &str, header_capture_list: &str) -> super::super::RequestTracePolicy {
        use dynamo_runtime::config::environment_names::llm::request_trace as env;
        let mut policy = None;
        temp_env::with_vars(
            [
                (env::DYN_REQUEST_TRACE_RECORDS, Some("request_payload")),
                (env::DYN_REQUEST_TRACE_PAYLOAD_SAMPLE_RATIO, Some(ratio)),
                (
                    env::DYN_REQUEST_TRACE_HTTP_HEADER_CAPTURE_LIST,
                    Some(header_capture_list),
                ),
            ],
            || policy = Some(super::super::config::load_policy_from_env_for_test()),
        );
        policy.unwrap()
    }

    #[test]
    #[serial_test::serial]
    fn sample_ratio_gates_payload_handle_and_headers() {
        let policy = payload_policy("0.5", "x-request-id");
        let request = create_test_request("test-model", false);
        let mut headers = HeaderMap::new();
        headers.insert("x-request-id", "client-id".parse().unwrap());

        let ids: Vec<String> = (0..64).map(|i| format!("sample-{i}")).collect();
        let (kept, dropped): (Vec<&String>, Vec<&String>) =
            ids.iter().partition(|id| policy.should_capture_payload(id));
        assert!(!kept.is_empty() && !dropped.is_empty());

        for id in &kept {
            assert!(create_handle_with_policy(&policy, true, &request, id, None, None).is_some());
            assert!(capture_http_headers_with_policy(&policy, id, &headers).is_some());
        }
        for id in &dropped {
            assert!(create_handle_with_policy(&policy, true, &request, id, None, None).is_none());
            assert!(capture_http_headers_with_policy(&policy, id, &headers).is_none());
        }
    }

    #[test]
    #[serial_test::serial]
    fn zero_sample_ratio_skips_headers_and_handle() {
        let policy = payload_policy("0", "x-request-id");
        let request = create_test_request("test-model", false);
        let mut headers = HeaderMap::new();
        headers.insert("x-request-id", "client-id".parse().unwrap());

        assert!(capture_http_headers_with_policy(&policy, "any-id", &headers).is_none());
        assert!(create_handle_with_policy(&policy, true, &request, "any-id", None, None).is_none());
    }

    #[test]
    fn request_payload_preserves_stop_ids_and_omits_upload_capabilities() {
        let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test", "messages": [{"role": "user", "content": "hello"}],
            "stop": [576], "stop_token_ids": [7],
            "nvext": {"extra_fields": ["timing"], "metadata_upload": {"kind": "generation_artifact", "contents": [], "mode": "object_store", "destination": {"kind": "presigned_http_put", "url": "https://storage.example/object?sig=secret", "required_headers": {"x-token": "private-token"}, "expires_at": "2030-01-01T00:00:00Z", "max_bytes": 1024, "object_id": "object-1"}}}
        })).unwrap();
        let handle =
            create_handle_with_config(&request, "test-id", true, true, None, None).unwrap();
        assert!(request.nvext.as_ref().unwrap().metadata_upload.is_some());
        let payload = super::super::RequestTracePayload {
            request_id: "test-id".into(),
            endpoint: "openai.chat_completion".into(),
            model: "test".into(),
            request: Some(handle.request.clone()),
            response: None,
            http_request_headers: None,
            payload_complete: false,
            payload_drop_reason: Some("test".into()),
        };
        let trace = serde_json::to_string(&payload).unwrap();
        let captured: serde_json::Value = serde_json::from_str(&trace).unwrap();
        assert_eq!(captured["request"]["stop"], serde_json::json!([576]));
        assert_eq!(
            captured["request"]["stop_token_ids"],
            serde_json::json!([7])
        );
        assert!(
            serde_json::to_value(&request)
                .unwrap()
                .get("stop_token_ids")
                .is_none()
        );
        let restored: super::super::RequestTracePayload = serde_json::from_str(&trace).unwrap();
        assert_eq!(
            restored
                .request
                .unwrap()
                .unsupported_fields
                .get("stop_token_ids"),
            Some(&serde_json::json!([7]))
        );
        assert!(!trace.contains("metadata_upload"));
        assert!(!trace.contains("secret"));
        assert!(!trace.contains("private-token"));
        assert_eq!(
            handle.request.nvext.as_ref().unwrap().extra_fields,
            Some(vec!["timing".into()])
        );
    }

    #[test]
    fn request_payload_records_disabled_skips_store_true_payloads() {
        let request = create_test_request("test-model", true);
        let handle = create_handle_with_config(&request, "test-id", true, false, None, None);

        assert!(
            handle.is_none(),
            "request_payload records disabled should skip payloads even with store=true"
        );
    }

    #[test]
    fn request_payload_model_override_is_applied_after_capture_gate() {
        let request = create_test_request("base|secret-source", true);
        let handle = create_handle_with_config(&request, "test-id", true, true, None, Some("base"))
            .expect("payload handle");

        assert_eq!(handle.model, "base");
        assert_eq!(handle.request.inner.model, "base");
        assert_eq!(request.inner.model, "base|secret-source");
    }

    #[test]
    fn response_model_override_is_applied_only_for_sanitized_runtime_payloads() {
        let runtime_request = create_test_request("base|secret-source", true);
        let runtime_handle = create_handle_with_config(
            &runtime_request,
            "runtime-id",
            true,
            true,
            None,
            Some("base"),
        )
        .expect("runtime payload handle");
        let mut runtime_response = Some(Arc::new(create_test_response("ok")));
        runtime_handle.apply_response_model_override(&mut runtime_response);
        assert_eq!(runtime_response.unwrap().inner.model, "base");

        let ordinary_request = create_test_request("served-alias", true);
        let ordinary_handle =
            create_handle_with_config(&ordinary_request, "ordinary-id", true, true, None, None)
                .expect("ordinary payload handle");
        let mut ordinary_response = Some(Arc::new(create_test_response("ok")));
        Arc::make_mut(ordinary_response.as_mut().unwrap())
            .inner
            .model = "canonical".to_string();
        ordinary_handle.apply_response_model_override(&mut ordinary_response);
        assert_eq!(ordinary_response.unwrap().inner.model, "canonical");
    }

    #[test]
    fn capture_http_headers_records_only_allowlisted() {
        let capture_list = vec!["x-request-id".to_string(), "nvcf-function-id".to_string()];

        let mut headers = HeaderMap::new();
        headers.insert("x-request-id", "abc-123".parse().unwrap());
        headers.insert("NVCF-Function-Id", "fn-9".parse().unwrap());
        headers.insert("authorization", "Bearer secret".parse().unwrap());

        let captured = capture_http_headers_with_lists(&headers, &capture_list, &[])
            .expect("allowlisted headers are captured");
        assert_eq!(
            captured.get("x-request-id").map(String::as_str),
            Some("abc-123")
        );
        assert_eq!(
            captured.get("nvcf-function-id").map(String::as_str),
            Some("fn-9")
        );
        assert!(
            !captured.contains_key("authorization"),
            "non-allowlisted header must never be captured"
        );
    }

    #[test]
    fn capture_http_headers_empty_list_captures_nothing() {
        let mut headers = HeaderMap::new();
        headers.insert("x-request-id", "abc-123".parse().unwrap());

        assert!(
            capture_http_headers_with_lists(&headers, &[], &[]).is_none(),
            "empty allowlist must capture nothing"
        );
    }

    #[test]
    fn capture_http_headers_joins_repeated_headers() {
        let capture_list = vec!["x-tag".to_string()];

        let mut headers = HeaderMap::new();
        headers.append("x-tag", "a".parse().unwrap());
        headers.append("x-tag", "b".parse().unwrap());

        let captured = capture_http_headers_with_lists(&headers, &capture_list, &[])
            .expect("repeated header is captured");
        assert_eq!(captured.get("x-tag").map(String::as_str), Some("a, b"));
    }

    #[test]
    fn capture_http_headers_omits_repeated_empty_values() {
        let capture_list = vec!["x-tag".to_string()];

        let mut headers = HeaderMap::new();
        headers.append("x-tag", "".parse().unwrap());
        headers.append("x-tag", "".parse().unwrap());

        assert!(
            capture_http_headers_with_lists(&headers, &capture_list, &[]).is_none(),
            "repeated empty values must be omitted, not joined into \", \""
        );
    }

    #[test]
    fn capture_http_headers_skips_empty_values_when_joining() {
        let capture_list = vec!["x-tag".to_string()];

        let mut headers = HeaderMap::new();
        headers.append("x-tag", "".parse().unwrap());
        headers.append("x-tag", "tenant-a".parse().unwrap());

        let captured = capture_http_headers_with_lists(&headers, &capture_list, &[])
            .expect("non-empty value is captured");
        assert_eq!(captured.get("x-tag").map(String::as_str), Some("tenant-a"));
    }

    #[test]
    fn capture_http_headers_matches_a_prefix_family() {
        let capture_list = vec!["x-someplatform-*".to_string(), "x-request-id".to_string()];

        let mut headers = HeaderMap::new();
        headers.insert("x-someplatform-tenant", "acme".parse().unwrap());
        headers.insert("x-someplatform-region", "us-east".parse().unwrap());
        headers.insert("x-request-id", "abc-123".parse().unwrap());
        headers.insert("x-unrelated", "nope".parse().unwrap());

        let captured = capture_http_headers_with_lists(&headers, &capture_list, &[])
            .expect("prefix entry captures the family");
        assert_eq!(
            captured.keys().map(String::as_str).collect::<Vec<_>>(),
            vec![
                "x-request-id",
                "x-someplatform-region",
                "x-someplatform-tenant"
            ],
            "a prefix entry captures every matching name and nothing else"
        );
        assert_eq!(
            captured.get("x-someplatform-tenant").map(String::as_str),
            Some("acme"),
            "keys are the header names off the request, not the configured entry"
        );
    }

    #[test]
    fn capture_http_headers_denylist_subtracts_from_a_prefix_match() {
        let capture_list = vec!["x-someplatform-*".to_string()];
        let deny_list = vec!["x-someplatform-internal-token".to_string()];

        let mut headers = HeaderMap::new();
        headers.insert("x-someplatform-tenant", "acme".parse().unwrap());
        headers.insert("x-someplatform-internal-token", "secret".parse().unwrap());

        let captured = capture_http_headers_with_lists(&headers, &capture_list, &deny_list)
            .expect("the rest of the family is still captured");
        assert_eq!(
            captured.keys().map(String::as_str).collect::<Vec<_>>(),
            vec!["x-someplatform-tenant"]
        );
        assert!(
            !captured.contains_key("x-someplatform-internal-token"),
            "a denied name must not reach the record"
        );
    }

    #[test]
    fn capture_http_headers_denylist_accepts_prefix_entries() {
        let capture_list = vec!["x-someplatform-*".to_string()];
        let deny_list = vec!["x-someplatform-internal-*".to_string()];

        let mut headers = HeaderMap::new();
        headers.insert("x-someplatform-tenant", "acme".parse().unwrap());
        headers.insert("x-someplatform-internal-token", "secret".parse().unwrap());
        headers.insert("x-someplatform-internal-trace", "secret".parse().unwrap());

        let captured = capture_http_headers_with_lists(&headers, &capture_list, &deny_list)
            .expect("the non-denied name is still captured");
        assert_eq!(
            captured.keys().map(String::as_str).collect::<Vec<_>>(),
            vec!["x-someplatform-tenant"]
        );
    }

    #[test]
    fn capture_http_headers_denylist_applies_to_literal_entries() {
        let capture_list = vec!["x-request-id".to_string(), "x-tenant".to_string()];
        let deny_list = vec!["x-tenant".to_string()];

        let mut headers = HeaderMap::new();
        headers.insert("x-request-id", "abc-123".parse().unwrap());
        headers.insert("x-tenant", "acme".parse().unwrap());

        let captured = capture_http_headers_with_lists(&headers, &capture_list, &deny_list)
            .expect("the allowed literal is still captured");
        assert_eq!(
            captured.keys().map(String::as_str).collect::<Vec<_>>(),
            vec!["x-request-id"],
            "the denylist subtracts on the literal path too, not just under a prefix"
        );
    }

    #[test]
    fn capture_http_headers_denylist_only_subtracts() {
        let capture_list = vec!["x-request-id".to_string()];
        let deny_list = vec!["x-tenant".to_string()];

        let mut headers = HeaderMap::new();
        headers.insert("x-request-id", "abc-123".parse().unwrap());
        headers.insert("x-tenant", "acme".parse().unwrap());

        let captured = capture_http_headers_with_lists(&headers, &capture_list, &deny_list)
            .expect("capture list still applies");
        assert_eq!(
            captured.keys().map(String::as_str).collect::<Vec<_>>(),
            vec!["x-request-id"],
            "naming an uncaptured header in the denylist changes nothing"
        );
    }

    #[test]
    fn capture_http_headers_bare_star_entry_captures_nothing() {
        // The capture-all sentinel is deferred until captured values are redacted. If a
        // bare `*` survives config parsing it must not silently become capture-all.
        let mut headers = HeaderMap::new();
        headers.insert("authorization", "Bearer secret".parse().unwrap());
        headers.insert("x-request-id", "abc-123".parse().unwrap());

        for capture_list in [vec!["*".to_string()], vec!["**".to_string()]] {
            assert!(
                capture_http_headers_with_lists(&headers, &capture_list, &[]).is_none(),
                "an all-`*` capture entry must not capture every header"
            );
        }
    }

    #[test]
    fn capture_http_headers_deny_all_sentinel_subtracts_everything() {
        // Deny-all only ever subtracts, so it is honoured rather than dropped. Failing
        // open on an explicit denial would be the dangerous direction here.
        let capture_list = vec!["x-someplatform-*".to_string(), "x-request-id".to_string()];

        let mut headers = HeaderMap::new();
        headers.insert("x-someplatform-tenant", "acme".parse().unwrap());
        headers.insert("x-request-id", "abc-123".parse().unwrap());

        for deny in [vec!["*".to_string()], vec!["**".to_string()]] {
            assert!(
                capture_http_headers_with_lists(&headers, &capture_list, &deny).is_none(),
                "an all-`*` deny entry must subtract every captured header"
            );
        }
    }

    #[test]
    fn capture_http_headers_interior_star_is_matched_literally() {
        let capture_list = vec!["x-*-id".to_string()];

        let mut headers = HeaderMap::new();
        headers.insert("x-request-id", "abc-123".parse().unwrap());

        assert!(
            capture_http_headers_with_lists(&headers, &capture_list, &[]).is_none(),
            "`*` is only a trailing prefix marker, so an interior one matches no real name"
        );
    }

    #[test]
    fn capture_http_headers_joins_repeats_matched_by_a_prefix() {
        let capture_list = vec!["x-someplatform-*".to_string()];

        let mut headers = HeaderMap::new();
        headers.append("x-someplatform-tag", "tenant-a".parse().unwrap());
        headers.append("x-someplatform-tag", "".parse().unwrap());
        headers.append("x-someplatform-tag", "tenant-b".parse().unwrap());

        let captured = capture_http_headers_with_lists(&headers, &capture_list, &[])
            .expect("prefix match captures repeats");
        assert_eq!(
            captured.get("x-someplatform-tag").map(String::as_str),
            Some("tenant-a, tenant-b"),
            "repeats join and empty values drop, same as the literal path"
        );
    }

    /// Test-only constructor. `create_handle` gates on env vars + a cached
    /// `OnceLock` policy, which is too brittle for a focused bus-roundtrip test.
    impl RequestPayloadHandle {
        pub(crate) fn for_test(request_id: &str, model: &str, streaming: bool) -> Self {
            Self {
                requested_streaming: streaming,
                request_id: request_id.to_string(),
                model: model.to_string(),
                response_model_override: None,
                event_time: SystemTime::now(),
                request: Arc::new(create_test_request(model, true)),
                http_request_headers: None,
            }
        }
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn emit_publishes_one_combined_record_with_and_without_response() {
        // Exercises the contract: `emit` publishes exactly one request trace
        // payload record. With a response present the record carries both
        // request and response; with `None` it carries the request only.
        crate::request_trace::init_bus_for_test(8);
        let mut rx = crate::request_trace::subscribe();

        RequestPayloadHandle::for_test("payload-test-req-ok", "test-model", true)
            .emit(Some(Arc::new(create_test_response("hello"))), None);
        RequestPayloadHandle::for_test("payload-test-req-dropped", "test-model", true)
            .emit(None, Some("response_stream_dropped".to_string()));

        let mut records = HashMap::new();
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while records.len() < 2 {
                let record = rx.recv().await.expect("record receives ok");
                if record.event_type != crate::request_trace::RequestTraceEventType::RequestPayload
                {
                    continue;
                }
                let Some(payload) = record.payload.as_ref() else {
                    continue;
                };
                if matches!(
                    payload.request_id.as_str(),
                    "payload-test-req-ok" | "payload-test-req-dropped"
                ) {
                    records.insert(payload.request_id.clone(), record);
                }
            }
        })
        .await
        .expect("expected request payload records before timeout");

        let first = records
            .remove("payload-test-req-ok")
            .expect("payload-test-req-ok record");
        let second = records
            .remove("payload-test-req-dropped")
            .expect("payload-test-req-dropped record");

        assert_eq!(
            first.event_type,
            crate::request_trace::RequestTraceEventType::RequestPayload
        );
        let first_payload = first.payload.as_ref().expect("first payload");
        assert_eq!(first_payload.request_id, "payload-test-req-ok");
        assert!(first_payload.request.is_some());
        assert!(first_payload.response.is_some());
        assert!(first_payload.payload_complete);
        assert!(first_payload.payload_drop_reason.is_none());

        assert_eq!(
            second.event_type,
            crate::request_trace::RequestTraceEventType::RequestPayload
        );
        let second_payload = second.payload.as_ref().expect("second payload");
        assert_eq!(second_payload.request_id, "payload-test-req-dropped");
        assert!(second_payload.request.is_some());
        assert!(second_payload.response.is_none());
        assert!(
            !second_payload.payload_complete,
            "a record with no response must not claim to be complete"
        );
        assert_eq!(
            second_payload.payload_drop_reason.as_deref(),
            Some("response_stream_dropped")
        );
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn emit_without_response_or_reason_still_marks_the_record_incomplete() {
        // Guards a future call site that drops the response without saying why:
        // the record must be labelled, not left indistinguishable from a good one.
        crate::request_trace::init_bus_for_test(8);
        let mut rx = crate::request_trace::subscribe();

        RequestPayloadHandle::for_test("payload-test-req-unspecified", "test-model", true)
            .emit(None, None);

        let record = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            loop {
                let record = rx.recv().await.expect("record receives ok");
                if record.event_type != crate::request_trace::RequestTraceEventType::RequestPayload
                {
                    continue;
                }
                let Some(payload) = record.payload.as_ref() else {
                    continue;
                };
                if payload.request_id == "payload-test-req-unspecified" {
                    return record;
                }
            }
        })
        .await
        .expect("expected request payload record before timeout");

        let payload = record.payload.as_ref().expect("payload");
        assert!(payload.response.is_none());
        assert!(
            !payload.payload_complete,
            "a record with no response must not claim to be complete"
        );
        assert_eq!(payload.payload_drop_reason.as_deref(), Some("unspecified"));
    }
}
