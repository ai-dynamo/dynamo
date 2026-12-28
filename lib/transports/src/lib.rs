// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Network clients, socket configuration and binary framing.

pub mod ip_resolver;
pub mod nats;
pub mod quic;
pub mod slug;
pub mod tcp;
#[cfg(any(test, feature = "testing"))]
pub mod test_utils;
pub mod tls_utils;
pub mod two_part;
pub mod utils;
pub mod velo;
pub mod zmq;

pub mod config {
    pub mod env_config;
    pub use dynamo_env_names as environment_names;
    pub use dynamo_truthy::env_is_truthy;
}
