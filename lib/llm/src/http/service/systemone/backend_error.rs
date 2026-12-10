// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use axum::http::StatusCode;
use dynamo_runtime::error::{DynamoError, ErrorClass};

use super::{
    super::{error, metrics},
    DispatchError,
};

pub(super) fn classify(
    cause: &(dyn std::error::Error + 'static),
    invalid_request_status: StatusCode,
) -> DispatchError {
    if metrics::request_was_cancelled(cause) {
        return DispatchError::cancelled();
    }
    if metrics::request_was_rejected(cause) {
        return DispatchError {
            status: error::overload_status_code(),
            public_message: "SGLang scoring worker capacity is exhausted",
            detail: "backend capacity exhausted".to_string(),
            retry_after: true,
            is_capacity_exhausted: true,
        };
    }
    if let Some(error) = error::find_canonical_error_in_chain(cause) {
        if error.reason().as_str() == "runtime.unclassified" {
            return DispatchError::unavailable("native scoring transport failed");
        }
        if let error::ClientErrorAction::Respond {
            status,
            public_message,
        } = error::http_action_for_error(error)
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
