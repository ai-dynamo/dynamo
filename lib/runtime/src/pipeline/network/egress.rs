// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

pub mod addressed_router;

pub mod push_router;
pub mod route_span;

// Unified request plane interface and implementations
pub use dynamo_planes::request::{nats_client, tcp_client, unified_client};

use super::*;

fn has_missing_encoder_result_refusal(error: &(dyn std::error::Error + 'static)) -> bool {
    let mut current = Some(error);
    while let Some(error) = current {
        if let Some(error) = error.downcast_ref::<DynamoError>()
            && error.reason().as_str() == "backend.encoder_result_missing"
        {
            return true;
        }
        current = error.source();
    }
    false
}
