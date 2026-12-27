// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Startup readiness through an engine's standard gRPC health service.

use std::time::Duration;

use tokio::time::{Instant, sleep_until, timeout_at};
use tonic_health_v14::pb::health_check_response::ServingStatus;
use tonic_health_v14::pb::{HealthCheckRequest, health_client::HealthClient};
use tonic_v14::Code;

use super::v14::GrpcChannelPool;

/// Why [`wait_until_serving`] stopped before the service reported `SERVING`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NotServing {
    /// The engine has no standard health service for it (`NOT_FOUND` or
    /// `UNIMPLEMENTED`), so waiting cannot help. Holds the gRPC status.
    Unavailable(String),
    /// The deadline passed. Holds the last check's outcome.
    Deadline(String),
}

/// Check `service` every `retry_interval` until it reports `SERVING` or
/// `deadline` passes.
pub async fn wait_until_serving(
    pool: &GrpcChannelPool,
    service: &str,
    deadline: Instant,
    retry_interval: Duration,
) -> Result<(), NotServing> {
    loop {
        let mut client = HealthClient::new(pool.next_channel());
        let check = client.check(HealthCheckRequest {
            service: service.to_string(),
        });
        let last = match timeout_at(deadline, check).await {
            Ok(Ok(response)) => {
                let status = ServingStatus::try_from(response.into_inner().status)
                    .unwrap_or(ServingStatus::Unknown);
                if status == ServingStatus::Serving {
                    return Ok(());
                }
                format!("reported {}", status.as_str_name())
            }
            Ok(Err(status)) if matches!(status.code(), Code::NotFound | Code::Unimplemented) => {
                return Err(NotServing::Unavailable(status.to_string()));
            }
            Ok(Err(status)) => format!("health check failed: {status}"),
            Err(_) => "health check exceeded the startup deadline".to_string(),
        };
        let now = Instant::now();
        if now >= deadline {
            return Err(NotServing::Deadline(last));
        }
        // A retry interval past the clock's range waits until the deadline.
        let retry_at = now.checked_add(retry_interval).unwrap_or(deadline);
        sleep_until(retry_at.min(deadline)).await;
    }
}
