// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! State the frontend keeps for one request, in process.
//!
//! Nothing here is serialized: the messages that carry these types hold them in
//! `#[serde(skip)]` fields, so they never reach a client or a worker.

pub mod migration;
pub mod token_parser;
pub mod tracker;
