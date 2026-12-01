// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `--dyn-structural-tag` value and its resolution.

use dynamo_model_card::local_model::runtime_config::{StructuralTagConfig, StructuralTagScope};
use dynamo_runtime::config::parse_bool_opt;

/// An explicit `--dyn-structural-tag` value; `StructuralTagFlag(None)` is `false`.
#[derive(Clone, Debug, PartialEq)]
pub struct StructuralTagFlag(pub Option<StructuralTagConfig>);

/// An explicit structural-tag flag's value, or the always-on policy when there
/// is no flag and `on_by_default`.
pub fn resolve_structural_tag(
    flag: Option<&StructuralTagFlag>,
    on_by_default: bool,
) -> Option<StructuralTagConfig> {
    match flag {
        Some(StructuralTagFlag(config)) => config.clone(),
        None => on_by_default.then(always_on),
    }
}

fn always_on() -> StructuralTagConfig {
    StructuralTagConfig {
        scope: StructuralTagScope::Always,
        ..Default::default()
    }
}

/// Parses a `--dyn-structural-tag` value: `true`, `false`, or a JSON object.
pub fn parse_structural_tag(value: &str) -> Result<StructuralTagFlag, String> {
    if let Some(enabled) = parse_bool_opt(value) {
        return Ok(StructuralTagFlag(enabled.then(always_on)));
    }
    let mut config: serde_json::Value =
        serde_json::from_str(value).map_err(|error| error.to_string())?;
    let Some(fields) = config.as_object_mut() else {
        return Err("expected true, false, or a JSON object".to_string());
    };
    // Unlike the wire type, the flag defaults scope to `always`.
    fields.entry("scope").or_insert_with(|| "always".into());
    StructuralTagConfig::from_value_strict(config)
        .map(|config| StructuralTagFlag(Some(config)))
        .map_err(|error| error.to_string())
}
