// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use axum::http::StatusCode;
use dynamo_error::http::{
    ClientErrorAction, find_canonical_error_in_chain, http_action_for_error, overload_status_code,
};
use dynamo_runtime::error::{DynamoError, ErrorClass};

use super::DispatchError;

pub(super) fn classify(
    cause: &(dyn std::error::Error + 'static),
    invalid_request_status: StatusCode,
) -> DispatchError {
    if dynamo_error::request_was_cancelled(cause) {
        return DispatchError::cancelled();
    }
    // Preserve System One's deadline response for class budget expiry.
    if let Some(error) = dynamo_error::queue_budget_error(cause) {
        return DispatchError {
            status: super::StatusCode::GATEWAY_TIMEOUT,
            public_message: "Request deadline exceeded",
            detail: error.reason().as_str().to_string(),
            retry_after: false,
            is_capacity_exhausted: false,
        };
    }
    if dynamo_error::request_was_rejected(cause) {
        return DispatchError {
            status: overload_status_code(),
            public_message: "scoring worker capacity is exhausted",
            detail: "backend capacity exhausted".to_string(),
            retry_after: true,
            is_capacity_exhausted: true,
        };
    }
    if let Some(error) = find_canonical_error_in_chain(cause) {
        if error.reason().as_str() == "runtime.unclassified" {
            return DispatchError::unavailable("native scoring transport failed");
        }
        if let ClientErrorAction::Respond {
            status,
            public_message,
        } = http_action_for_error(error)
        {
            let class = error.class();
            return DispatchError {
                status: if class == ErrorClass::InvalidRequest {
                    invalid_request_status
                } else {
                    status
                },
                public_message,
                detail: error.reason().as_str().to_string(),
                retry_after: class == ErrorClass::CapacityExhausted,
                is_capacity_exhausted: class == ErrorClass::CapacityExhausted,
            };
        }
    }
    DispatchError::unavailable("native scoring engine failed")
}

pub(super) fn classify_stream(
    cause: DynamoError,
    invalid_request_status: StatusCode,
) -> DispatchError {
    if cause.class() == ErrorClass::BackendProtocol {
        DispatchError::malformed("invalid native scoring stream")
    } else {
        classify(&cause, invalid_request_status)
    }
}
