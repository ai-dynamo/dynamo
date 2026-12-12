// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Agent-group fairness accounting and admission decisions.

pub mod events;

use thiserror::Error;

#[derive(Clone, Debug, Error)]
#[error("Duru accounting: {0}")]
pub struct DuruError(pub String);

pub type Result<T> = std::result::Result<T, DuruError>;
