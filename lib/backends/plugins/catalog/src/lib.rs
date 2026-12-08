// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The empty catalog used when a custom image does not replace Dynamo's engine catalog slot.

use dynamo_backend_common::plugins::{EnginePluginRegistry, EnginePluginRegistryError};

/// Register the engine plugins linked into this image.
///
/// A custom image replaces this crate with one whose `register` calls each of its engine
/// plugins' `register`. The default catalog is intentionally empty: the engines Dynamo ships
/// register separately from `dynamo-engine-plugins`, so replacing this crate adds engine types
/// alongside them rather than displacing them.
pub fn register(_registry: &mut EnginePluginRegistry) -> Result<(), EnginePluginRegistryError> {
    Ok(())
}
