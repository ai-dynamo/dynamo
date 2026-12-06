// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Request header → context metadata extraction.
//!
//! Any request header whose name starts with `DYNAMO_METADATA_HEADER_PREFIX_DEFAULT`
//! (or the value of the `DYN_METADATA_HEADER` env var) is stripped of its prefix
//! and becomes an entry of the request's context metadata map.
//!
//! Example: `x-dynamo-meta-tenant: acme` → `metadata["tenant"] = "acme"`.
//!
//! The frontend's HTTP and gRPC services and the inference gateway's endpoint picker
//! all extract metadata here, so one request yields the same map on every path.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use axum::http::HeaderMap;

/// Default header prefix for context metadata injected from HTTP request headers.
/// Overridable at startup via the [`DYNAMO_METADATA_HEADER_ENV`] environment variable.
pub const DYNAMO_METADATA_HEADER_PREFIX_DEFAULT: &str = "x-dynamo-meta-";

/// Environment variable that overrides [`DYNAMO_METADATA_HEADER_PREFIX_DEFAULT`].
pub const DYNAMO_METADATA_HEADER_ENV: &str = "DYN_METADATA_HEADER";

const DYNAMO_METADATA_MAX_ENTRIES_DEFAULT: usize = 64;
const DYNAMO_METADATA_MAX_TOTAL_BYTES_DEFAULT: usize = 64 * 1024;

static METADATA_HEADER_PREFIX: OnceLock<String> = OnceLock::new();

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum MetadataHeaderError {
    #[error("metadata headers exceed the limit of {limit} entries")]
    TooManyEntries { limit: usize },
    #[error("metadata headers exceed the limit of {limit_bytes} bytes")]
    TooLarge { limit_bytes: usize },
}

fn metadata_header_prefix() -> &'static str {
    METADATA_HEADER_PREFIX.get_or_init(|| {
        std::env::var(DYNAMO_METADATA_HEADER_ENV)
            .ok()
            .map(|prefix| prefix.trim().to_ascii_lowercase())
            .unwrap_or_else(|| DYNAMO_METADATA_HEADER_PREFIX_DEFAULT.to_string())
    })
}

fn is_sensitive_metadata(raw_key: &str, raw_value: &str) -> bool {
    let value: &str = raw_value.trim_start();
    raw_key.eq_ignore_ascii_case("authorization")
        || value
            .get(.."bearer ".len())
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("bearer "))
}

fn insert_metadata_entry(
    out: &mut BTreeMap<String, String>,
    total_bytes: &mut usize,
    raw_key: &str,
    raw_value: &str,
) -> Result<(), MetadataHeaderError> {
    // Lifecycle capture is selected by the frontend, never by caller metadata.
    if raw_key.eq_ignore_ascii_case(dynamo_runtime::telemetry::LIFECYCLE_ROOT_METADATA_KEY) {
        return Ok(());
    }
    if out.contains_key(raw_key) {
        return Ok(());
    }

    if is_sensitive_metadata(raw_key, raw_value) {
        return Ok(());
    }

    if out.len() >= DYNAMO_METADATA_MAX_ENTRIES_DEFAULT {
        return Err(MetadataHeaderError::TooManyEntries {
            limit: DYNAMO_METADATA_MAX_ENTRIES_DEFAULT,
        });
    }

    let value = raw_value.trim();
    let entry_bytes = raw_key.len() + value.len();
    if *total_bytes + entry_bytes > DYNAMO_METADATA_MAX_TOTAL_BYTES_DEFAULT {
        return Err(MetadataHeaderError::TooLarge {
            limit_bytes: DYNAMO_METADATA_MAX_TOTAL_BYTES_DEFAULT,
        });
    }

    *total_bytes += entry_bytes;
    out.insert(raw_key.to_string(), value.to_string());
    Ok(())
}

fn extract_metadata_from_pairs(
    pairs: impl IntoIterator<Item = (impl AsRef<str>, impl AsRef<str>)>,
    prefix: &str,
) -> Result<BTreeMap<String, String>, MetadataHeaderError> {
    let mut out = BTreeMap::new();
    let mut total_bytes = 0;

    for (name, value) in pairs {
        let name = name.as_ref();
        let Some(raw_key) = name.strip_prefix(prefix) else {
            continue;
        };
        insert_metadata_entry(&mut out, &mut total_bytes, raw_key, value.as_ref())?;
    }

    Ok(out)
}

/// Extract all `<prefix><key>: <value>` headers as a metadata map.
///
/// Headers that are not valid UTF-8 are silently skipped.
/// If a header is repeated, the first value wins.
/// Requests exceeding 64 entries or 64 KiB of key/value payload are rejected.
pub fn extract_metadata_from_http(
    headers: &HeaderMap,
) -> Result<BTreeMap<String, String>, MetadataHeaderError> {
    let prefix = metadata_header_prefix();
    extract_metadata_from_pairs(
        headers
            .iter()
            .filter_map(|(name, value)| value.to_str().ok().map(|value| (name.as_str(), value))),
        prefix,
    )
}

/// Extract metadata from raw `(name, value)` header pairs.
///
/// If a header is repeated, the first value wins; values are trimmed.
/// Requests exceeding 64 entries or 64 KiB of key/value payload are rejected.
pub fn extract_metadata_from_header_pairs(
    pairs: impl IntoIterator<Item = (impl AsRef<str>, impl AsRef<str>)>,
) -> Result<BTreeMap<String, String>, MetadataHeaderError> {
    extract_metadata_from_pairs(
        pairs
            .into_iter()
            .map(|(name, value)| (name.as_ref().to_ascii_lowercase(), value)),
        metadata_header_prefix(),
    )
}

/// Extract metadata from `(name, value)` pairs whose names are already lowercase, as
/// HTTP/2 and gRPC deliver them.
///
/// If a name is repeated, the first value wins; values are trimmed.
/// Requests exceeding 64 entries or 64 KiB of key/value payload are rejected.
pub fn extract_metadata_from_lowercase_pairs(
    pairs: impl IntoIterator<Item = (impl AsRef<str>, impl AsRef<str>)>,
) -> Result<BTreeMap<String, String>, MetadataHeaderError> {
    extract_metadata_from_pairs(pairs, metadata_header_prefix())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderName;

    #[test]
    fn callers_cannot_enable_lifecycle_capture_through_metadata() {
        let key = dynamo_runtime::telemetry::LIFECYCLE_ROOT_METADATA_KEY;
        for prefix in ["x-dynamo-meta-", "custom-meta-"] {
            let metadata = extract_metadata_from_pairs(
                [
                    (format!("{prefix}{key}"), "v1"),
                    (format!("{prefix}tenant"), "test"),
                ],
                prefix,
            )
            .unwrap();
            assert!(!metadata.contains_key(key));
            assert_eq!(metadata.get("tenant").map(String::as_str), Some("test"));
        }
    }

    fn header_name(name: String) -> HeaderName {
        name.parse::<HeaderName>().unwrap()
    }

    #[test]
    fn test_extract_metadata_strips_prefix() {
        let mut headers = HeaderMap::new();
        headers.insert(
            header_name(format!("{}tenant", DYNAMO_METADATA_HEADER_PREFIX_DEFAULT)),
            " acme ".parse().unwrap(),
        );
        headers.insert(
            header_name(format!("{}user-id", DYNAMO_METADATA_HEADER_PREFIX_DEFAULT)),
            "u42".parse().unwrap(),
        );
        headers.insert(
            header_name(format!(
                "{}authorization",
                DYNAMO_METADATA_HEADER_PREFIX_DEFAULT
            )),
            "Bearer secret".parse().unwrap(),
        );
        headers.insert(
            header_name(format!("{}token", DYNAMO_METADATA_HEADER_PREFIX_DEFAULT)),
            "Bearer secret".parse().unwrap(),
        );
        headers.insert(
            header_name(format!(
                "{}policy-class",
                DYNAMO_METADATA_HEADER_PREFIX_DEFAULT
            )),
            " latency ".parse().unwrap(),
        );
        headers.insert("x-request-id", "irrelevant".parse().unwrap());

        let meta = extract_metadata_from_http(&headers).unwrap();
        assert_eq!(meta.get("tenant").map(String::as_str), Some("acme"));
        assert_eq!(meta.get("user-id").map(String::as_str), Some("u42"));
        assert_eq!(
            meta.get("policy-class").map(String::as_str),
            Some("latency")
        );
        assert!(!meta.contains_key("x-request-id"));
        assert!(!meta.contains_key("authorization"));
        assert!(!meta.contains_key("token"));
    }

    #[test]
    fn test_extract_metadata_applies_entry_and_total_size_limits() {
        let mut headers = HeaderMap::new();
        let near_budget = "a".repeat(DYNAMO_METADATA_MAX_TOTAL_BYTES_DEFAULT - 1);
        headers.insert(
            header_name(format!("{}a", DYNAMO_METADATA_HEADER_PREFIX_DEFAULT)),
            "ok".parse().unwrap(),
        );
        headers.insert(
            header_name(format!("{}b", DYNAMO_METADATA_HEADER_PREFIX_DEFAULT)),
            near_budget.parse().unwrap(),
        );

        let err = extract_metadata_from_http(&headers).unwrap_err();

        assert_eq!(
            err,
            MetadataHeaderError::TooLarge {
                limit_bytes: DYNAMO_METADATA_MAX_TOTAL_BYTES_DEFAULT
            }
        );
    }

    #[test]
    fn test_extract_metadata_from_header_pairs_matches_frontend_semantics() {
        // EPP receives headers as ordered (name, value) pairs from Envoy: the
        // extractor must apply the same prefix, trimming, first-wins, and
        // case-insensitive name matching as the frontend's HeaderMap path.
        let headers: Vec<(String, String)> = vec![
            (
                format!("{}policy-class", DYNAMO_METADATA_HEADER_PREFIX_DEFAULT),
                " latency ".to_string(),
            ),
            // Mixed-case names (possible from HTTP/1.1 upstreams) must match.
            ("X-Dynamo-Meta-Tenant".to_string(), "acme".to_string()),
            // Repeated header: the first value wins.
            (
                format!("{}policy-class", DYNAMO_METADATA_HEADER_PREFIX_DEFAULT),
                "throughput".to_string(),
            ),
            ("x-request-id".to_string(), "irrelevant".to_string()),
        ];

        let meta = extract_metadata_from_header_pairs(
            headers.iter().map(|(k, v)| (k.as_str(), v.as_str())),
        )
        .unwrap();
        assert_eq!(
            meta.get("policy-class").map(String::as_str),
            Some("latency")
        );
        assert_eq!(meta.get("tenant").map(String::as_str), Some("acme"));
        assert!(!meta.contains_key("x-request-id"));
    }

    #[test]
    fn test_extract_metadata_from_header_pairs_applies_limits() {
        let headers: Vec<(String, String)> = (0..DYNAMO_METADATA_MAX_ENTRIES_DEFAULT + 1)
            .map(|i| {
                (
                    format!("{}{i}", DYNAMO_METADATA_HEADER_PREFIX_DEFAULT),
                    "v".to_string(),
                )
            })
            .collect();

        let err = extract_metadata_from_header_pairs(
            headers.iter().map(|(k, v)| (k.as_str(), v.as_str())),
        )
        .unwrap_err();

        assert!(
            matches!(err, MetadataHeaderError::TooManyEntries { .. }),
            "unexpected error: {err}"
        );
    }
}
