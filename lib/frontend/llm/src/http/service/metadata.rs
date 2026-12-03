// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Request header → context metadata extraction.
//!
//! The extraction rules live in [`dynamo_frontend_protocols::metadata`] and are re-exported
//! here. This module adds the two pieces that need this crate's dependencies: gRPC metadata
//! maps and the request-trace `x-request-id` entry.

use std::collections::BTreeMap;

use axum::http::HeaderMap;
use dynamo_frontend_protocols::metadata::extract_metadata_from_lowercase_pairs;
use dynamo_runtime::pipeline::Context;
use tonic::metadata::{KeyAndValueRef, MetadataMap};

pub use dynamo_frontend_protocols::metadata::{
    DYNAMO_METADATA_HEADER_ENV, DYNAMO_METADATA_HEADER_PREFIX_DEFAULT, MetadataHeaderError,
    extract_metadata_from_header_pairs, extract_metadata_from_http,
};

const X_REQUEST_ID_HEADER: &str = "x-request-id";

pub(super) fn attach_x_request_id<T: Send + Sync + 'static>(
    request: &mut Context<T>,
    headers: &HeaderMap,
) {
    if !dynamo_telemetry::request_trace::is_enabled() {
        return;
    }

    if let Some(x_request_id) = headers
        .get(X_REQUEST_ID_HEADER)
        .and_then(|value| value.to_str().ok())
    {
        request.insert(
            dynamo_telemetry::request_trace::X_REQUEST_ID_CONTEXT_KEY,
            x_request_id.to_string(),
        );
    }
}

/// Extract all `<prefix><key>: <value>` gRPC metadata entries as a metadata map.
///
/// Binary metadata entries and non-UTF-8 values are ignored.
/// If a key is repeated, the first value wins.
pub fn extract_metadata_from_grpc(
    metadata: &MetadataMap,
) -> Result<BTreeMap<String, String>, MetadataHeaderError> {
    extract_metadata_from_lowercase_pairs(metadata.iter().filter_map(|entry| {
        let KeyAndValueRef::Ascii(name, value) = entry else {
            return None;
        };
        value.to_str().ok().map(|value| (name.as_str(), value))
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tonic::metadata::{MetadataKey, MetadataValue};

    #[test]
    fn test_extract_metadata_from_grpc_skips_binary_and_applies_same_policy() {
        let mut metadata = MetadataMap::new();
        metadata.insert(
            MetadataKey::from_bytes(b"x-dynamo-meta-tenant").unwrap(),
            MetadataValue::try_from(" acme ").unwrap(),
        );
        metadata.append(
            MetadataKey::from_bytes(b"x-dynamo-meta-tenant").unwrap(),
            MetadataValue::try_from("other").unwrap(),
        );
        metadata.insert_bin(
            MetadataKey::from_bytes(b"x-dynamo-meta-secret-bin").unwrap(),
            MetadataValue::from_bytes(b"opaque"),
        );

        let meta = extract_metadata_from_grpc(&metadata).unwrap();
        assert_eq!(meta.get("tenant").map(String::as_str), Some("acme"));
        assert_eq!(meta.len(), 1);
    }
}
