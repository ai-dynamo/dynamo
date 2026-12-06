// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Experimental API types.
//!
//! Items here have no compatibility guarantee: Dynamo can change or remove one in any release,
//! without a deprecation period, including the wire format between a frontend and a worker.
//! Each API has its own submodule and is imported by name from [`crate::types::experimental`],
//! so that a dependence on it is visible where it is used.

pub mod actions;
