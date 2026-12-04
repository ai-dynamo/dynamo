// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! # Dynamo LLM
//!
//! The Dynamo frontend: the OpenAI/Anthropic HTTP and KServe gRPC services, the entrypoints that
//! build them, and the frontend's load reporting. The model catalog, preprocessing, and routing live
//! in `dynamo-discovery`, `dynamo-preprocessor`, and `dynamo-router-host`.

pub mod entrypoint;
pub(crate) mod frontend_input;
mod frontend_load;
pub mod grpc;
pub mod http;

#[cfg(test)]
#[path = "../../../runtime/src/test_utils.rs"]
mod test_utils;
