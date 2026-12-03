// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Header sanitization for external model selectors.
//!
//! Credentials and cookies must never be forwarded to external selectors.
//! Selectors receive only an explicit allowlist of safe routing/session headers
//! plus any operator-configured additions (excluding denied sensitive headers).

use std::collections::BTreeMap;

use http::HeaderMap;

/// Headers that are never forwarded to external selectors, even if named in an
/// operator's extra allowlist.
const DENIED_HEADERS: &[&str] = &[
    "authorization",
    "proxy-authorization",
    "x-api-key",
    "cookie",
    "set-cookie",
    "x-auth-token",
];

/// Exact header names forwarded by default.
const DEFAULT_ALLOWED_EXACT: &[&str] = &[
    "anthropic-version",
    "content-type",
    "session-id",
    "thread-id",
    "x-gateway-model-name",
    "x-openai-subagent",
    "x-parent-session-id",
    "x-request-id",
    "x-session-id",
];

/// Lowercase header prefixes forwarded by default.
const DEFAULT_ALLOWED_PREFIXES: &[&str] = &["x-dynamo-", "x-claude-code-", "x-codex-"];

/// Controls which incoming HTTP headers are forwarded to an external selector.
#[derive(Clone, Debug, Default)]
pub struct HeaderFilter {
    extra_allowed: Vec<String>,
}

impl HeaderFilter {
    pub fn new(extra_allowed: impl IntoIterator<Item = impl Into<String>>) -> Self {
        let extra_allowed = extra_allowed
            .into_iter()
            .map(|name| name.into().trim().to_ascii_lowercase())
            .filter(|name| !name.is_empty() && !is_denied(name))
            .collect();
        Self { extra_allowed }
    }

    pub fn is_allowed(&self, name: &str) -> bool {
        let lower = name.to_ascii_lowercase();
        if is_denied(&lower) {
            return false;
        }
        DEFAULT_ALLOWED_EXACT.contains(&lower.as_str())
            || DEFAULT_ALLOWED_PREFIXES
                .iter()
                .any(|prefix| lower.starts_with(prefix))
            || self.extra_allowed.iter().any(|allowed| allowed == &lower)
    }

    /// Extract allowed UTF-8 header values as a deterministic map.
    pub fn extract(&self, headers: &HeaderMap) -> BTreeMap<String, String> {
        let mut out = BTreeMap::new();
        for (name, value) in headers {
            let key = name.as_str();
            if !self.is_allowed(key) {
                continue;
            }
            if let Ok(text) = value.to_str() {
                let lower = key.to_ascii_lowercase();
                out.entry(lower)
                    .and_modify(|existing: &mut String| {
                        existing.push_str(", ");
                        existing.push_str(text);
                    })
                    .or_insert_with(|| text.to_owned());
            }
        }
        out
    }
}

fn is_denied(lower: &str) -> bool {
    DENIED_HEADERS.contains(&lower)
}

#[cfg(test)]
mod tests {
    use http::{HeaderName, HeaderValue};

    use super::*;

    #[test]
    fn forwards_agent_and_routing_headers_and_strips_credentials() {
        let mut headers = HeaderMap::new();
        for (name, value) in [
            ("authorization", "Bearer secret-token"),
            ("x-api-key", "sk-secret"),
            ("cookie", "session=secret"),
            ("x-dynamo-session-id", "sess-1"),
            ("x-claude-code-session-id", "cc-1"),
            ("thread-id", "codex-1"),
            ("x-request-id", "req-1"),
            ("x-custom-tier", "gold"),
            ("x-unlisted", "ignored"),
        ] {
            headers.insert(
                HeaderName::from_bytes(name.as_bytes()).unwrap(),
                HeaderValue::from_str(value).unwrap(),
            );
        }

        // Attempting to allowlist authorization must still be blocked.
        let filter = HeaderFilter::new(["authorization", "x-custom-tier"]);
        let extracted = filter.extract(&headers);

        assert!(!extracted.contains_key("authorization"));
        assert!(!extracted.contains_key("x-api-key"));
        assert!(!extracted.contains_key("cookie"));
        assert!(!extracted.contains_key("x-unlisted"));
        assert_eq!(extracted["x-dynamo-session-id"], "sess-1");
        assert_eq!(extracted["x-claude-code-session-id"], "cc-1");
        assert_eq!(extracted["thread-id"], "codex-1");
        assert_eq!(extracted["x-request-id"], "req-1");
        assert_eq!(extracted["x-custom-tier"], "gold");
    }
}
