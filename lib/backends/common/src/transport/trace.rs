// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// Build an engine RPC with the current span as its W3C trace parent.
/// Without a runtime trace layer this sends no trace metadata.
pub fn traced_request<T>(message: T) -> tonic::Request<T> {
    let mut request = tonic::Request::new(message);
    let Some(context) = dynamo_runtime::logging::get_distributed_tracing_context() else {
        return request;
    };
    // The runtime checks the widths and hex digits of span attributes, but permits
    // all-zero IDs and uppercase digits. Neither is valid on the wire.
    for id in [&context.trace_id, &context.span_id] {
        if id.bytes().all(|b| b == b'0') || id.bytes().any(|b| b.is_ascii_uppercase()) {
            return request;
        }
    }
    let Ok(parent) = bytes::Bytes::from(context.create_traceparent()).try_into() else {
        return request;
    };
    let metadata = request.metadata_mut();
    metadata.insert("traceparent", parent);
    if let Some(state) = context.tracestate
        && dynamo_runtime::logging::is_valid_tracestate(&state)
    {
        // W3C allows horizontal tabs around members. gRPC requires printable ASCII.
        let state = if state.contains('\t') || state.starts_with(' ') || state.ends_with(' ') {
            state.trim().replace('\t', " ")
        } else {
            state
        };
        if let Ok(value) = bytes::Bytes::from(state).try_into() {
            metadata.insert("tracestate", value);
        }
    }
    request
}
