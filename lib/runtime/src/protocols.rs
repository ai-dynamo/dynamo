// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde::{Deserialize, Serialize};

pub mod annotated;
pub use dynamo_error::maybe_error;

/// Endpoint identity lives in `dynamo-router-protocol` so router and LoRA crates can name it
/// without depending on the runtime. Every path through `dynamo_runtime::protocols` resolves
/// unchanged.
pub use dynamo_router_protocol::endpoint::{ENDPOINT_SCHEME, EndpointId};

pub type LeaseId = i64;

#[derive(Debug, Clone, Serialize, Deserialize, Eq, PartialEq)]
pub struct Component {
    pub name: String,
    pub namespace: String,
}
