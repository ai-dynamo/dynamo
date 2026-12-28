// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::pipeline::network::ACK_REQUEST_TOO_LARGE_PREFIX;

#[test]
fn overload_payload_maps_to_worker_overloaded() {
    let err = detect_worker_rejection_response(b"Server overloaded: worker at capacity")
        .expect("should detect overload");
    assert_eq!(err.error_type(), ErrorType::WorkerOverloaded);
}

#[test]
fn unavailable_payload_maps_to_worker_unavailable() {
    let err = detect_worker_rejection_response(b"Server unavailable: unknown endpoint x")
        .expect("should detect unavailable");
    assert_eq!(err.error_type(), ErrorType::WorkerUnavailable);
}

#[test]
fn only_empty_ack_is_success() {
    assert!(detect_worker_rejection_response(b"").is_none());
    for reply in [
        b"Unknown endpoint: x".as_slice(),
        b"Invalid endpoint path",
        b"Read error: bad record",
        br#"{"data":"chunk"}"#,
        b"\xff",
    ] {
        let err = detect_worker_rejection_response(reply).unwrap();
        assert_eq!(err.error_type(), ErrorType::WorkerUnavailable);
    }
}

#[test]
fn current_and_legacy_size_rejections_are_payload_too_large() {
    for prefix in [ACK_REQUEST_TOO_LARGE_PREFIX, "Read error:"] {
        let reply = format!("{prefix} message too large: 7315 bytes (max: 4096 bytes)");
        let err = detect_worker_rejection_response(reply.as_bytes()).unwrap();
        assert_eq!(err.error_type(), ErrorType::PayloadTooLarge);
        assert_eq!(
            err.public_message(),
            Some(crate::pipeline::network::egress::tcp_client::MAX_MESSAGE_SIZE_USER_MESSAGE)
        );
        assert!(
            anyhow::Error::new(err)
                .chain()
                .any(|cause| cause.to_string().contains("7315"))
        );
    }
}

/// The ACK parser shipped in v1.7 and v1.8, without its comments.
/// It accepts any reply without a known prefix as success.
fn released_detect_worker_rejection_response(res_bytes: &[u8]) -> Option<DynamoError> {
    const OVERLOAD_PREFIX: &[u8] = b"Server overloaded:";
    let unavailable_prefix = crate::pipeline::network::ACK_UNAVAILABLE_PREFIX.as_bytes();

    let error_type = if res_bytes.starts_with(OVERLOAD_PREFIX) {
        ErrorType::WorkerOverloaded
    } else if res_bytes.starts_with(unavailable_prefix) {
        ErrorType::WorkerUnavailable
    } else {
        return None;
    };

    let msg = String::from_utf8_lossy(res_bytes).into_owned();
    Some(
        DynamoError::builder()
            .error_type(error_type)
            .message(msg)
            .build(),
    )
}

/// An older frontend must see a size rejection as an overload, not a successful
/// ACK, or it waits for a response stream the worker never opens. Overload also
/// keeps it from quarantining the healthy worker, as unavailable would.
#[test]
fn released_parser_does_not_mistake_size_rejection_for_success() {
    let reply = format!("{ACK_REQUEST_TOO_LARGE_PREFIX} message too large: 7315 bytes");
    let err = released_detect_worker_rejection_response(reply.as_bytes())
        .expect("an older frontend must detect the rejection");
    assert_eq!(err.error_type(), ErrorType::WorkerOverloaded);
}

#[test]
fn detected_overload_preserves_worker_scope() {
    let err = detect_worker_rejection_response(b"Server overloaded: test").expect("should detect");
    let any_err: anyhow::Error = err.into();
    assert!(crate::error::match_error_chain(
        any_err.as_ref(),
        &[ErrorType::WorkerOverloaded],
        &[]
    ));
}
