// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Endpoint-local LoRA demand protocol, independent of scheduler replication.

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DemandEvent {
    pub incarnation: u64,
    pub attempt: u64,
    pub adapter: String,
    pub kind: DemandKind,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum DemandKind {
    Accepted,
    Renewed,
    Released,
    #[serde(other)]
    Unknown,
}
