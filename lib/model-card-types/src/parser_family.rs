// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unified parser family names a model deployment card may select through
//! `tool_call_parser` and `reasoning_parser`, the Dynamo aliases for them, and the rule
//! that pairs the two selectors into one family. The parsers themselves live in
//! `dynamo-parsers-v2`; routing a request to one stays with the protocol layer.

use dynamo_parsers_v2::{UnifiedParserRegistration, resolve_unified_parser_pair_in};
use std::sync::LazyLock;

/// The `dynamo-parsers-v2` unified family that serves Qwen3.
///
/// `REGISTERED_UNIFIED_FAMILIES` accepts both `qwen3` and the `qwen3_coder` alias for
/// the same XML grammar; `qwen3` is the canonical registry name and the one the
/// conformance corpus uses, so it is what this module passes and logs.
pub const QWEN3_UNIFIED_FAMILY: &str = "qwen3";
pub const KIMI_K2_UNIFIED_FAMILY: &str = "kimi_k2";
pub const KIMI_K3_UNIFIED_FAMILY: &str = "kimi_k3";
pub const DEEPSEEK_V41_UNIFIED_FAMILY: &str = "deepseek_v41";
pub const DEEPSEEK_V4_UNIFIED_FAMILY: &str = "deepseek_v4";
pub const GEMMA4_UNIFIED_FAMILY: &str = "gemma4";
pub const GLM47_UNIFIED_FAMILY: &str = "glm47";
pub const MUSE_UNIFIED_FAMILY: &str = "muse_glimmer";
/// The `dynamo-parsers-v2` unified family that serves Beam. Dynamo has no v1 Beam
/// parser, so the `beam` + `beam` pair routes to the unified parser without
/// `DYN_PARSER_VERSION=2`, like DeepSeek V4.1.
pub const BEAM_UNIFIED_FAMILY: &str = "beam";
pub const MUSE_SPARK_UNIFIED_FAMILY: &str = "muse_spark";
/// Nemotron 3 (Ultra, Super, 3.5 Super): `nemotron_v3` forced reasoning over the
/// Qwen3-Coder XML tool grammar. Model cards pair `--dyn-tool-call-parser qwen3_coder`
/// with `--dyn-reasoning-parser nemotron_v3`.
pub const NEMOTRON_V3_UNIFIED_FAMILY: &str = "nemotron_v3";
/// The `dynamo-parsers-v2` unified family for Mistral v11+ (`[TOOL_CALLS]NAME[ARGS]{json}`).
/// The registry maps the `mistral` parser name to it, and the unified
/// parser rejects pre-v11 tokenizers at model setup.
pub const MISTRAL_UNIFIED_FAMILY: &str = "mistral_4";
/// Solar Open2: `<|think:start|>` reasoning, usually opened by the prompt, plus
/// `<|tool_call:start|>` key/value tool calls.
pub const SOLAR_OPEN2_UNIFIED_FAMILY: &str = "solar_open2";

/// Read the statically linked catalog once after any startup registrations.
pub static PARSER_REGISTRY: LazyLock<Vec<UnifiedParserRegistration>> =
    LazyLock::new(dynamo_parsers_v2::unified_parser_registrations);

/// Canonical family names and aliases share one route for registration, stream, and batch.
pub fn canonical_family(parser: &str) -> Option<&'static str> {
    registration(parser).map(|entry| entry.descriptor.family.as_str())
}

pub fn registration(selector: &str) -> Option<&'static UnifiedParserRegistration> {
    PARSER_REGISTRY
        .iter()
        .find(|entry| entry.descriptor.accepts(selector))
        .or_else(|| resolve_unified_parser_pair_in(&PARSER_REGISTRY, Some(selector), None))
}

/// Selectable names include the aliases and legacy selectors declared by each family.
pub static FAMILY_NAMES: LazyLock<Vec<&'static str>> = LazyLock::new(|| {
    let mut names: Vec<_> = PARSER_REGISTRY
        .iter()
        .flat_map(|entry| {
            let descriptor = &entry.descriptor;
            std::iter::once(&descriptor.family)
                .chain(&descriptor.aliases)
                .chain(&descriptor.legacy_configuration_selectors)
                .map(String::as_str)
        })
        .collect();
    names.sort_unstable();
    names.dedup();
    names
});

pub fn configured_family(
    tool_call_parser: Option<&str>,
    reasoning_parser: Option<&str>,
) -> Option<&'static str> {
    configured_registration(tool_call_parser, reasoning_parser)
        .map(|entry| entry.descriptor.family.as_str())
}

pub fn configured_registration(
    tool_call_parser: Option<&str>,
    reasoning_parser: Option<&str>,
) -> Option<&'static UnifiedParserRegistration> {
    resolve_unified_parser_pair_in(&PARSER_REGISTRY, tool_call_parser, reasoning_parser)
}

/// The tool-call and reasoning parsers a model is configured with.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ConfiguredParsers<'a> {
    pub tool_call_parser: Option<&'a str>,
    pub reasoning_parser: Option<&'a str>,
}

impl ConfiguredParsers<'_> {
    /// The unified family the two parsers select, by [`configured_family`].
    pub fn family(&self) -> Option<&'static str> {
        configured_family(self.tool_call_parser, self.reasoning_parser)
    }

    /// Whether a named tool is rendered eagerly instead of keeping the full catalog.
    pub fn renders_named_tool_eagerly(&self) -> bool {
        self.family() == Some(MUSE_SPARK_UNIFIED_FAMILY)
    }

    /// Whether the configured grammar can replay distinct Responses phases.
    pub fn preserves_response_message_phases(&self) -> bool {
        configured_registration(self.tool_call_parser, self.reasoning_parser)
            .is_some_and(|entry| entry.descriptor.preserve_message_phases)
    }
}

/// Every selectable unified family name, aliases included.
pub fn unified_family_names() -> &'static [&'static str] {
    &FAMILY_NAMES
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairs_only_qwen3_coder_with_qwen3() {
        assert_eq!(
            configured_family(Some("qwen3_coder"), Some("qwen3")),
            Some(QWEN3_UNIFIED_FAMILY)
        );
        // A single configured half selects the same family.
        assert_eq!(configured_family(Some("qwen3_coder"), None), Some("qwen3"));
        assert_eq!(configured_family(None, Some("qwen3")), Some("qwen3"));
        assert_eq!(configured_family(None, None), None);
        // Right tool parser, wrong reasoning family.
        assert_eq!(
            configured_family(Some("qwen3_coder"), Some("deepseek_r1")),
            None
        );
        // Right reasoning parser, wrong tool family.
        assert_eq!(configured_family(Some("kimi_k2"), Some("qwen3")), None);
        // The canonical name and Dynamo tool alias select the same owner.
        assert_eq!(
            configured_family(Some("qwen3"), Some("qwen3")),
            Some("qwen3")
        );
    }

    #[test]
    fn nemotron_pairs_qwen3_coder_with_nemotron_v3_reasoning() {
        // The released reasoning parser also answers to `nemotron3`; the canonical
        // spelling is covered by `eight_family_routing_all_modes`.
        assert_eq!(
            configured_family(Some("qwen3_coder"), Some("nemotron3")),
            Some(NEMOTRON_V3_UNIFIED_FAMILY)
        );
        assert_eq!(
            configured_family(None, Some("nemotron3")),
            Some(NEMOTRON_V3_UNIFIED_FAMILY)
        );
        // The reverse pairing (Nemotron tool half, Qwen reasoning) names no owner.
        assert_eq!(configured_family(Some("nemotron_v3"), Some("qwen3")), None);
        assert_eq!(
            configured_family(Some("kimi_k2"), Some("nemotron_v3")),
            None
        );
        // The older Nemotron JSON tool grammar is not the shared XML one.
        assert_eq!(
            configured_family(Some("qwen3_coder"), Some("nemotron_nano")),
            None
        );
    }
}
