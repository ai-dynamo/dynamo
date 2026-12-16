// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Experimental backend APIs.
//!
//! Items here have no compatibility guarantee: Dynamo can change or remove one in any release,
//! without a deprecation period. Each API has its own submodule and is imported by name, so
//! that a backend's dependence on it is visible where it is used:
//!
//! ```
//! use dynamo_backend_common::experimental::actions::ActionEngine;
//! use dynamo_backend_common::experimental::connection::EnginePlugin;
//! ```
//!
//! An experimental engine kind joins [`crate::engine`] when it is ready.

pub mod actions;
pub mod connection;
