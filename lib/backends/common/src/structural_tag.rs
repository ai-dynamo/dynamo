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
    let config = serde_json::from_str(value).map_err(|error| error.to_string())?;
    flag_from_json(config)
}

fn flag_from_json(mut config: serde_json::Value) -> Result<StructuralTagFlag, String> {
    if let Some(enabled) = config.as_bool() {
        return Ok(StructuralTagFlag(enabled.then(always_on)));
    }
    let Some(fields) = config.as_object_mut() else {
        return Err("expected true, false, or a JSON object".to_string());
    };
    // Unlike the wire type, the flag defaults scope to `always`.
    fields.entry("scope").or_insert_with(|| "always".into());
    StructuralTagConfig::from_value_strict(config)
        .map(|config| StructuralTagFlag(Some(config)))
        .map_err(|error| error.to_string())
}

/// As an engine plugin's parameter, the flag takes what `--dyn-structural-tag` takes, by the
/// same rules: `true`, `false`, or an object whose unknown key is an error and whose missing
/// scope is `always`.
impl<'de> serde::Deserialize<'de> for StructuralTagFlag {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = serde_json::Value::deserialize(deserializer)?;
        flag_from_json(value).map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_json_objects_and_rejects_other_values() {
        let auto = StructuralTagConfig {
            tool_arguments_any_order: true,
            ..Default::default()
        };
        // `None` is a rejected value.
        for (value, expected) in [
            // A missing scope is `always`, not the wire type's `auto`.
            ("{}", Some(always_on())),
            (
                r#"{"scope": "auto", "tool_arguments_any_order": true}"#,
                Some(auto),
            ),
            // Strict: the wire type would ignore an unknown field.
            (r#"{"scopes": "always"}"#, None),
            // JSON, but not an object.
            ("[]", None),
            ("7", None),
            ("not json", None),
        ] {
            let parsed = parse_structural_tag(value).ok();
            assert_eq!(
                parsed,
                expected.map(|config| StructuralTagFlag(Some(config))),
                "{value}"
            );
        }
        // Boolean strings: `true` is `always`, `false` turns the tag off.
        assert_eq!(
            parse_structural_tag("true"),
            Ok(StructuralTagFlag(Some(always_on())))
        );
        assert_eq!(parse_structural_tag("false"), Ok(StructuralTagFlag(None)));
    }

    #[test]
    fn an_engine_parameter_parses_by_the_flag_rules() {
        let parameter = |json: &str| serde_json::from_str::<StructuralTagFlag>(json).ok();
        // A missing scope is `always`, as on the command line, not the wire type's `auto`.
        assert_eq!(parameter("{}"), Some(StructuralTagFlag(Some(always_on()))));
        assert_eq!(
            parameter("true"),
            Some(StructuralTagFlag(Some(always_on())))
        );
        assert_eq!(parameter("false"), Some(StructuralTagFlag(None)));
        assert_eq!(
            parameter(r#"{"scope": "auto"}"#),
            Some(StructuralTagFlag(Some(StructuralTagConfig::default())))
        );
        // Strict: the wire type would ignore the mistyped key.
        assert_eq!(parameter(r#"{"scopes": "always"}"#), None);
        assert_eq!(parameter("7"), None);
    }
}
