// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Experimental API types.
//!
//! Items here have no compatibility guarantee: Dynamo can change or remove one in any release,
//! without a deprecation period, including the wire format between a frontend and a worker.
//! Each API has its own submodule here, which [`crate::types::experimental`] re-exports next to
//! the stable API types. Import each API by name, so that a dependence on it is visible where
//! it is used.

pub mod actions;
pub mod policy;
