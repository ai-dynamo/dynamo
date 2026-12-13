// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Agent-group fairness accounting and admission decisions.

pub mod accounting;
pub mod calibration;
pub mod events;
pub mod history;
#[cfg(target_os = "linux")]
pub mod runtime;
#[cfg(target_os = "linux")]
pub mod transport;
#[cfg(target_os = "linux")]
pub mod worker;

use thiserror::Error;

#[derive(Clone, Debug, Error)]
#[error("Duru accounting: {0}")]
pub struct DuruError(pub String);

pub type Result<T> = std::result::Result<T, DuruError>;

#[cfg(target_os = "linux")]
mod classifier;
#[cfg(target_os = "linux")]
pub(crate) use classifier::register;
