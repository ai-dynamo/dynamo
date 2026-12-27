// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_metrics::request::{Endpoint, ErrorType, Metrics, RequestType, Status};
use std::time::Duration;

/// The detached handler can outlive the client. Wait for its guard to drop
/// before checking that this request contributed exactly one outcome.
pub async fn assert_cancelled(
    metrics: &Metrics,
    model: &str,
    endpoint: Endpoint,
    request_type: RequestType,
) {
    let count = |status, error| {
        metrics.get_request_counter(model, &endpoint, &request_type, &status, &error)
    };
    let counts = tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let counts = [
                count(Status::Success, ErrorType::None),
                count(Status::Error, ErrorType::Internal),
                count(Status::Error, ErrorType::Validation),
                count(Status::Error, ErrorType::Cancelled),
            ];
            if counts != [0; 4] {
                break counts;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("no request outcome recorded");
    assert_eq!(
        counts,
        [0, 0, 0, 1],
        "{endpoint}/{request_type} [success, internal, validation, cancelled]"
    );
    assert_eq!(metrics.get_inflight_count(model), 0);
}
