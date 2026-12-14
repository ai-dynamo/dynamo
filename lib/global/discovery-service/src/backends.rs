// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Implementations of [`crate::pool_discovery`], one module per
//! backend: registrations kept in memory, in DynamoDB or in Cosmos DB, and the
//! EndpointSlices that MCS imports. [`clock`] is the wall clock that the
//! shared stores decide leases on.

pub mod clock;
pub mod cosmosdb;
pub mod dynamodb;
pub mod kubernetes;
pub mod memory;
mod polled;
pub mod registered;
pub mod routers;
mod stream;
