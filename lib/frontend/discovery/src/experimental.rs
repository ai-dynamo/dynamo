// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Experimental APIs' engine types.
//!
//! Items here have no compatibility guarantee: see `dynamo_frontend_protocols::experimental`.
//! Each API has its own submodule here, which [`crate::types::experimental`] re-exports next to
//! the stable engine types. Import each API by name, so that a dependence on it is visible
//! where it is used.

pub mod actions;
