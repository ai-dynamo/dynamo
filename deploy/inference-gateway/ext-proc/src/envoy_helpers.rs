// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Envoy ext_proc protocol helpers: header extraction, metadata handling,
//! body chunking, and response construction.

use std::borrow::Cow;

use crate::proto::envoy::config::core::v3::{
    HeaderMap, HeaderValue, HeaderValueOption, header_value_option::HeaderAppendAction,
};
use crate::proto::envoy::service::ext_proc::v3::{
    BodyMutation, BodyResponse, CommonResponse, HeaderMutation, HeadersResponse, ImmediateResponse,
    ProcessingResponse, StreamedBodyResponse, TrailersResponse,
};
use crate::proto::envoy::r#type::v3::{HttpStatus, StatusCode};

/// EPP protocol constants from GAIE proposal 004-endpoint-picker-protocol
/// (<https://github.com/kubernetes-sigs/gateway-api-inference-extension>).
pub mod metadata {
    pub const SUBSET_FILTER_NAMESPACE: &str = "envoy.lb.subset_hint";
    pub const SUBSET_FILTER_KEY: &str = "x-gateway-destination-endpoint-subset";
    pub const DESTINATION_ENDPOINT_NAMESPACE: &str = "envoy.lb";
    pub const DESTINATION_ENDPOINT_KEY: &str = "x-gateway-destination-endpoint";
    pub const DESTINATION_ENDPOINT_SERVED_KEY: &str = "x-gateway-destination-endpoint-served";
    pub const PREFILLER_HOST_PORT_KEY: &str = "x-prefiller-host-port";
    pub const REQUEST_ID_HEADER_KEY: &str = "x-request-id";
}

/// Max body chunk size (62 KB). Envoy implementations cap at 64 KB;
/// we use a safe margin below that.
const BODY_BYTE_LIMIT: usize = 62_000;

/// System-owned headers that must not leak to the backend.
const SYSTEM_OWNED_HEADERS: &[&str] = &[
    "x-gateway-inference-fairness-id",
    "x-gateway-inference-objective",
    "x-gateway-model-name-rewrite",
    "x-gateway-destination-endpoint-subset",
    "x-gateway-destination-endpoint",
    "x-gateway-destination-endpoint-served",
    metadata::PREFILLER_HOST_PORT_KEY,
    "content-length",
];

pub fn is_system_owned_header(key: &str) -> bool {
    let lower = key.to_ascii_lowercase();
    SYSTEM_OWNED_HEADERS.iter().any(|h| *h == lower)
}

/// Gateway-control headers that must be stripped from the *client* request
/// before it reaches the backend, so a client can't spoof routing / model
/// rewriting by setting them itself. Removing an absent header is a no-op in
/// Envoy, so these are listed unconditionally.
///
/// Deliberately excludes two members of `SYSTEM_OWNED_HEADERS`:
///   - `x-gateway-destination-endpoint`: the EPP sets this authoritatively via
///     `OverwriteIfExistsOrAdd`, which already replaces any client value.
///     Listing it here too would make the result depend on Envoy's set-vs-remove
///     ordering and risk wiping the routing target we just set.
///   - `content-length`: managed by Envoy in `FULL_DUPLEX_STREAMED` mode (the
///     EPP rewrites the body), so we leave length handling to Envoy.
const STRIPPED_REQUEST_HEADERS: &[&str] = &[
    "x-gateway-inference-fairness-id",
    "x-gateway-inference-objective",
    "x-gateway-model-name-rewrite",
    "x-gateway-destination-endpoint-subset",
    "x-gateway-destination-endpoint-served",
    metadata::PREFILLER_HOST_PORT_KEY,
];

/// Return whether this is the client-spoofable prefill endpoint header.
pub fn is_prefiller_host_port_header(key: &str) -> bool {
    key.eq_ignore_ascii_case(metadata::PREFILLER_HOST_PORT_KEY)
}

/// Build a `HeaderValueOption` that **replaces** any existing value for the key.
fn header_overwrite(key: &str, raw_value: &[u8]) -> HeaderValueOption {
    HeaderValueOption {
        header: Some(HeaderValue {
            key: key.to_string(),
            raw_value: raw_value.to_vec(),
            ..Default::default()
        }),
        append_action: HeaderAppendAction::OverwriteIfExistsOrAdd.into(),
        ..Default::default()
    }
}

/// Get the string value from a HeaderValue, preferring `raw_value` over `value`.
pub fn get_header_value(header: &HeaderValue) -> String {
    if !header.raw_value.is_empty() {
        String::from_utf8_lossy(&header.raw_value).into_owned()
    } else {
        header.value.clone()
    }
}

pub fn extract_header_value(headers: &HeaderMap, key: &str) -> Option<String> {
    let key_lower = key.to_ascii_lowercase();
    headers
        .headers
        .iter()
        .find(|h| h.key.to_ascii_lowercase() == key_lower)
        .map(get_header_value)
}

/// Preserve the full header list from the incoming request, retaining
/// duplicate keys. Returns a `Vec` of `(key, value)` pairs rather than
/// collapsing into a `HashMap` which would discard repeated headers.
pub fn collect_headers(header_map: &HeaderMap) -> Vec<(String, String)> {
    header_map
        .headers
        .iter()
        .map(|h| (h.key.clone(), get_header_value(h)))
        .collect()
}

/// Lookup a header value from a collected header list (case-insensitive).
pub fn find_header<'a>(headers: &'a [(String, String)], key: &str) -> Option<&'a str> {
    let key_lower = key.to_ascii_lowercase();
    headers
        .iter()
        .find(|(k, _)| k.to_ascii_lowercase() == key_lower)
        .map(|(_, v)| v.as_str())
}

/// Build the request-header response that tells Envoy where to route.
pub fn build_request_header_response(
    target_endpoint: &str,
    content_length: Option<usize>,
    extra_headers: &[(String, String)],
    selected_prefill_endpoint: Option<&str>,
) -> ProcessingResponse {
    let mut set_headers: Vec<HeaderValueOption> = vec![header_overwrite(
        metadata::DESTINATION_ENDPOINT_KEY,
        target_endpoint.as_bytes(),
    )];

    // Note: Content-Length is NOT set here. In FULL_DUPLEX_STREAMED body mode,
    // Envoy removes Content-Length and uses chunked transfer encoding.
    // Setting it would be rejected or ignored.
    let _ = content_length;

    for (key, value) in extra_headers {
        if key.starts_with(':')
            || key.to_ascii_lowercase().starts_with("x-envoy")
            || is_system_owned_header(key)
        {
            tracing::debug!(key = %key, "Skipping pseudo/envoy/system-owned header");
            continue;
        }
        tracing::debug!(key = %key, value = %value, "Adding header to ext_proc mutation");
        // OverwriteIfExistsOrAdd: these are gateway-owned routing headers
        // (x-dynamo-worker-instance-id, x-dynamo-prefill-instance-id, x-dynamo-dp-rank,
        // x-dynamo-routing-mode, nvext.token_data, ...). The backend must
        // treat the EPP's value as authoritative; appending to a
        // client-supplied value would corrupt routing and let clients
        // smuggle in spoofed routing intent.
        set_headers.push(header_overwrite(key, value.as_bytes()));
    }

    if let Some(endpoint) = selected_prefill_endpoint {
        set_headers.push(header_overwrite(
            metadata::PREFILLER_HOST_PORT_KEY,
            endpoint.as_bytes(),
        ));
    }

    tracing::debug!(
        header_mutation_count = set_headers.len(),
        target_endpoint = %target_endpoint,
        "Built request header response — ONLY routing headers, no original request headers"
    );
    for h in &set_headers {
        if let Some(hv) = &h.header {
            tracing::debug!(
                key = %hv.key,
                value = %String::from_utf8_lossy(&hv.raw_value),
                append_action = h.append_action,
                "[FINAL-MUTATION] Header in ext_proc set_headers"
            );
        }
    }

    // Strip client-supplied gateway-control headers so they can't reach the
    // backend and spoof routing / model rewriting. The EPP-owned destination
    // endpoint is set above and intentionally not in this list.
    let remove_headers: Vec<String> = STRIPPED_REQUEST_HEADERS
        .iter()
        // When a trusted value is present, OverwriteIfExistsOrAdd replaces the
        // client value. Avoid a set/remove ordering dependency in Envoy.
        .filter(|header| {
            selected_prefill_endpoint.is_none() || **header != metadata::PREFILLER_HOST_PORT_KEY
        })
        .map(|h| h.to_string())
        .collect();

    let dynamic_metadata = build_endpoint_metadata(target_endpoint);

    ProcessingResponse {
        response: Some(
            crate::proto::envoy::service::ext_proc::v3::processing_response::Response::RequestHeaders(
                HeadersResponse {
                    response: Some(CommonResponse {
                        clear_route_cache: true,
                        header_mutation: Some(HeaderMutation {
                            set_headers,
                            remove_headers,
                        }),
                        ..Default::default()
                    }),
                },
            ),
        ),
        dynamic_metadata: Some(dynamic_metadata),
        ..Default::default()
    }
}

/// Build the response-header response (pass-through, no mutations).
pub fn build_response_header_response() -> ProcessingResponse {
    ProcessingResponse {
        response: Some(
            crate::proto::envoy::service::ext_proc::v3::processing_response::Response::ResponseHeaders(
                HeadersResponse {
                    response: Some(CommonResponse::default()),
                },
            ),
        ),
        ..Default::default()
    }
}

/// Build chunked body responses for request path.
pub fn build_request_body_responses(body: &[u8]) -> Vec<ProcessingResponse> {
    build_request_body_responses_with_eos(body, true)
}

pub(crate) fn build_request_body_responses_with_eos(
    body: &[u8],
    set_eos: bool,
) -> Vec<ProcessingResponse> {
    build_chunked_body_responses(body, set_eos)
        .into_iter()
        .map(|common_resp| ProcessingResponse {
            response: Some(
                crate::proto::envoy::service::ext_proc::v3::processing_response::Response::RequestBody(
                    BodyResponse {
                        response: Some(common_resp),
                    },
                ),
            ),
            ..Default::default()
        })
        .collect()
}

/// Build chunked body responses for response path.
pub fn build_response_body_responses(
    body: &[u8],
    set_eos: bool,
    dynamic_metadata: Option<prost_types::Struct>,
) -> Vec<ProcessingResponse> {
    let mut responses: Vec<ProcessingResponse> = build_chunked_body_responses(body, set_eos)
        .into_iter()
        .map(|common_resp| ProcessingResponse {
            response: Some(
                crate::proto::envoy::service::ext_proc::v3::processing_response::Response::ResponseBody(
                    BodyResponse {
                        response: Some(common_resp),
                    },
                ),
            ),
            ..Default::default()
        })
        .collect();

    if let (Some(last), Some(dm)) = (responses.last_mut(), dynamic_metadata) {
        last.dynamic_metadata = Some(dm);
    }

    responses
}

/// Acknowledge request trailers without changing them.
pub(crate) fn build_request_trailer_response() -> ProcessingResponse {
    ProcessingResponse {
        response: Some(
            crate::proto::envoy::service::ext_proc::v3::processing_response::Response::RequestTrailers(
                TrailersResponse::default(),
            ),
        ),
        ..Default::default()
    }
}

/// Build a response-trailer response.
pub fn build_response_trailer_response() -> ProcessingResponse {
    ProcessingResponse {
        response: Some(
            crate::proto::envoy::service::ext_proc::v3::processing_response::Response::ResponseTrailers(
                TrailersResponse {
                    header_mutation: None,
                },
            ),
        ),
        ..Default::default()
    }
}

/// Build an ImmediateResponse for error cases.
pub fn build_error_response(status_code: StatusCode, body: Option<&str>) -> ProcessingResponse {
    ProcessingResponse {
        response: Some(
            crate::proto::envoy::service::ext_proc::v3::processing_response::Response::ImmediateResponse(
                ImmediateResponse {
                    status: Some(HttpStatus {
                        code: status_code.into(),
                    }),
                    body: body.map(|b| b.as_bytes().to_vec()).unwrap_or_default(),
                    ..Default::default()
                },
            ),
        ),
        ..Default::default()
    }
}

/// Build the eviction response (HTTP 429).
pub fn build_eviction_response() -> ProcessingResponse {
    build_error_response(
        StatusCode::TooManyRequests,
        Some("request evicted by flow control"),
    )
}

/// Split body bytes into chunks of BODY_BYTE_LIMIT, wrapping each in a
/// CommonResponse with StreamedBodyResponse. Mirrors the Go `BuildChunkedBodyResponses`.
fn build_chunked_body_responses(body: &[u8], set_eos: bool) -> Vec<CommonResponse> {
    if body.is_empty() {
        return vec![CommonResponse {
            body_mutation: Some(BodyMutation {
                mutation: Some(
                    crate::proto::envoy::service::ext_proc::v3::body_mutation::Mutation::StreamedResponse(
                        StreamedBodyResponse {
                            body: vec![],
                            end_of_stream: set_eos,
                        },
                    ),
                ),
            }),
            ..Default::default()
        }];
    }

    let mut responses = Vec::new();
    let mut offset = 0;

    while offset < body.len() {
        let end = std::cmp::min(offset + BODY_BYTE_LIMIT, body.len());
        let chunk = &body[offset..end];
        let eos = set_eos && end >= body.len();

        responses.push(CommonResponse {
            body_mutation: Some(BodyMutation {
                mutation: Some(
                    crate::proto::envoy::service::ext_proc::v3::body_mutation::Mutation::StreamedResponse(
                        StreamedBodyResponse {
                            body: chunk.to_vec(),
                            end_of_stream: eos,
                        },
                    ),
                ),
            }),
            ..Default::default()
        });
        offset = end;
    }

    responses
}

/// Build the `dynamic_metadata` Struct that tells Envoy the target endpoint.
/// Layout: `{"envoy.lb": {"x-gateway-destination-endpoint": "<endpoint>"}}`
fn build_endpoint_metadata(endpoint: &str) -> prost_types::Struct {
    use prost_types::{Struct, Value, value::Kind};

    let inner = Struct {
        fields: [(
            metadata::DESTINATION_ENDPOINT_KEY.to_string(),
            Value {
                kind: Some(Kind::StringValue(endpoint.to_string())),
            },
        )]
        .into(),
    };

    Struct {
        fields: [(
            metadata::DESTINATION_ENDPOINT_NAMESPACE.to_string(),
            Value {
                kind: Some(Kind::StructValue(inner)),
            },
        )]
        .into(),
    }
}

/// Replace occurrences of the target (internal) model name with the incoming
/// (client-facing) model name in the response body bytes. Borrows the body
/// unchanged when the names match, when either is empty, or when the body
/// does not name the target model, so a token chunk is copied once, into
/// its ext_proc message, rather than twice.
///
/// Works on the bytes, not on a string: a streamed chunk can end inside a
/// multi-byte character, and its bytes must reach the client as they came.
pub fn rewrite_model_name<'a>(
    body: &'a [u8],
    target_model: &str,
    incoming_model: &str,
) -> Cow<'a, [u8]> {
    if target_model.is_empty() || incoming_model.is_empty() || target_model == incoming_model {
        return Cow::Borrowed(body);
    }

    let old = format!("\"model\":\"{target_model}\"");
    let new = format!("\"model\":\"{incoming_model}\"");
    if let Some(rewritten) = replace_bytes(body, old.as_bytes(), new.as_bytes()) {
        return Cow::Owned(rewritten);
    }

    let old_spaced = format!("\"model\": \"{target_model}\"");
    let new_spaced = format!("\"model\": \"{incoming_model}\"");
    match replace_bytes(body, old_spaced.as_bytes(), new_spaced.as_bytes()) {
        Some(rewritten) => Cow::Owned(rewritten),
        None => Cow::Borrowed(body),
    }
}

/// `haystack` with every `needle` replaced by `replacement`, or `None` when
/// `needle` does not occur, so an unchanged chunk is never copied.
fn replace_bytes(haystack: &[u8], needle: &[u8], replacement: &[u8]) -> Option<Vec<u8>> {
    if needle.is_empty() {
        return None;
    }
    let find = |within: &[u8]| {
        within
            .windows(needle.len())
            .position(|window| window == needle)
    };
    let first = find(haystack)?;
    let mut out = Vec::with_capacity(haystack.len() - needle.len() + replacement.len());
    out.extend_from_slice(&haystack[..first]);
    out.extend_from_slice(replacement);
    let mut rest = &haystack[first + needle.len()..];
    while let Some(at) = find(rest) {
        out.extend_from_slice(&rest[..at]);
        out.extend_from_slice(replacement);
        rest = &rest[at + needle.len()..];
    }
    out.extend_from_slice(rest);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewrite_model_name_borrows_unchanged_chunks() {
        let chunk = br#"data: {"model":"served","choices":[]}"#;
        assert!(matches!(
            rewrite_model_name(chunk, "served", "served"),
            Cow::Borrowed(_)
        ));
        assert!(matches!(
            rewrite_model_name(chunk, "", "alias"),
            Cow::Borrowed(_)
        ));
        assert!(matches!(
            rewrite_model_name(chunk, "other", "alias"),
            Cow::Borrowed(_)
        ));
    }

    #[test]
    fn rewrite_model_name_replaces_the_target_model() {
        assert_eq!(
            rewrite_model_name(br#"{"model":"served","id":1}"#, "served", "alias").as_ref(),
            br#"{"model":"alias","id":1}"#
        );
        assert_eq!(
            rewrite_model_name(br#"{"model": "served"}"#, "served", "alias").as_ref(),
            br#"{"model": "alias"}"#
        );
        assert_eq!(
            rewrite_model_name(
                br#"[{"model":"served"},{"model":"served"}]"#,
                "served",
                "alias"
            )
            .as_ref(),
            br#"[{"model":"alias"},{"model":"alias"}]"#
        );
    }

    /// A chunk can end inside a multi-byte character. Its bytes reach the
    /// client unchanged, whether or not the chunk names the model.
    #[test]
    fn rewrite_model_name_keeps_bytes_that_are_not_utf8() {
        // "€" is E2 82 AC; these chunks end after its first two bytes.
        let unnamed = b"data: {\"delta\":\"\xE2\x82";
        assert!(matches!(
            rewrite_model_name(unnamed, "served", "alias"),
            Cow::Borrowed(chunk) if chunk == unnamed
        ));

        let named = b"data: {\"model\":\"served\",\"delta\":\"\xE2\x82";
        assert_eq!(
            rewrite_model_name(named, "served", "alias").as_ref(),
            b"data: {\"model\":\"alias\",\"delta\":\"\xE2\x82"
        );
    }
}
