// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::path::Path;

use anyhow::{Context, Result};
use serde_json::Value;

pub(super) fn read_json(model_dir: &Path, filename: &str) -> Result<Value> {
    let path = model_dir.join(filename);
    let raw = std::fs::read_to_string(&path)
        .with_context(|| format!("mm-routing: failed to read {}", path.display()))?;
    serde_json::from_str(&raw)
        .with_context(|| format!("mm-routing: failed to parse {}", path.display()))
}
