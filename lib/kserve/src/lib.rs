// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The KServe v2 gRPC inference protocol.
//!
//! [`inference`] is the `inference` package of `proto/kserve.proto` and the `model_config.proto`
//! it imports: the messages, the `GRPCInferenceService` client and server, and Triton's
//! `ModelConfig`. Without features the crate is these generated types alone, so a KServe client,
//! server or mocker can name the protocol without linking the Dynamo frontend.
//!
//! The `convert` feature adds [`tensor`] and [`completions`], the conversions between these
//! messages and Dynamo's tensor and completion messages.

pub mod inference {
    tonic::include_proto!("inference");
}

#[cfg(feature = "convert")]
pub mod completions;
#[cfg(feature = "convert")]
pub mod tensor;
