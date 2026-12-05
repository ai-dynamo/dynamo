// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The structural-tag guided-decoding policy a worker publishes for tool-calling
//! requests, and the default for dropping tools when `tool_choice` is `none`.

use serde::{Deserialize, Serialize};

pub use dynamo_parsers::tool_calling::StructuralTagSchemaMode;

/// Controls when structural tags are activated based on `tool_choice`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum StructuralTagScope {
    #[default]
    Auto,
    Always,
}

/// Legacy structural-tag enablement field used by older frontends.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum StructuralTagMode {
    #[default]
    Off,
    On,
}

/// Controls which layer owns a reasoning boundary before structural-tag output.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum StructuralTagReasoningBoundary {
    /// Follow the reasoning-boundary policy advertised by the inference backend.
    #[default]
    Auto,
    /// Include reasoning and its closing marker in the structural tag.
    StructuralTag,
    /// Let the inference backend activate a suffix-only structural tag after reasoning.
    Backend,
}

/// Structural-tag guided-decoding policy for tool-calling requests.
///
/// Presence enables structural tags; absence disables operator-controlled tags.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(default)]
pub struct StructuralTagConfig {
    pub scope: StructuralTagScope,
    pub schema: StructuralTagSchemaMode,
    pub allow_tool_calls_with_structured_output: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exclude_special_tokens: Option<bool>,
    pub reasoning_boundary: StructuralTagReasoningBoundary,
    pub tool_arguments_any_order: bool,
}

impl StructuralTagConfig {
    pub fn from_value_strict(value: serde_json::Value) -> serde_json::Result<Self> {
        const FIELDS: &[&str] = &[
            "scope",
            "schema",
            "allow_tool_calls_with_structured_output",
            "exclude_special_tokens",
            "reasoning_boundary",
            "tool_arguments_any_order",
        ];

        if let Some(object) = value.as_object() {
            for field in object.keys() {
                if !FIELDS.contains(&field.as_str()) {
                    return Err(serde::de::Error::unknown_field(field, FIELDS));
                }
            }
        }
        serde_json::from_value(value)
    }
}

/// Default for whether a request with `tool_choice: none` drops its tools.
pub const fn default_exclude_tools_when_tool_choice_none() -> bool {
    true
}
