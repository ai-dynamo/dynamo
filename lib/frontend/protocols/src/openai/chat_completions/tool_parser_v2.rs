// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Parser-generation validation and legacy guided-JSON conversion.
//! Compatible families use `unified_parser` for streaming and batch.

use dynamo_env_names::llm as env_llm;
use std::sync::LazyLock;

use uuid::Uuid;

use dynamo_parsers::tool_calling::{
    CalledFunction, ToolCallResponse, ToolCallType, ToolDefinition,
};
use dynamo_parsers_v2::create_tool_parser_for_family;

use crate::openai::GuidedToolConstraint;

static V1_REASONING_PARSER_NAMES: LazyLock<Vec<&'static str>> =
    LazyLock::new(dynamo_parsers::reasoning::get_available_reasoning_parsers);

/// Map Dynamo tool-parser names onto the corresponding v2 registry family.
fn v2_family(parser: &str) -> Option<&'static str> {
    match parser {
        "qwen3_coder" => Some("qwen3_coder"),
        "deepseek_v4" | "deepseek-v4" | "deepseekv4" => Some("deepseek_v4"),
        "glm47" => Some("glm47"),
        _ => None,
    }
}

pub(crate) use crate::parser_version::ParserVersion;

pub fn selected_version() -> anyhow::Result<ParserVersion> {
    crate::parser_version::selected_parser_version()
}

/// Map engine-facing parser aliases onto the family keys used by
/// `dynamo-parsers-v2`.
pub(crate) fn canonical_family(family: &str) -> &str {
    match family {
        "deepseek-v4" | "deepseekv4" => "deepseek_v4",
        family => family,
    }
}

/// Whether the deployment explicitly selects parsers v2.
pub fn enabled() -> bool {
    match selected_version() {
        Ok(ParserVersion::V2) => true,
        Ok(ParserVersion::Auto | ParserVersion::V1) => false,
        Err(error) => panic!("invalid {}: {error:#}", env_llm::DYN_PARSER_VERSION),
    }
}

/// Reject unavailable parsers before model setup or raw-output parsing can fall back.
pub fn validate_parser_version(
    tool_call_parser: Option<&str>,
    reasoning_parser: Option<&str>,
) -> anyhow::Result<()> {
    validate_parser_version_for_mode(selected_version()?, tool_call_parser, reasoning_parser)
}

pub fn validate_tool_request_mode(
    version: ParserVersion,
    effective_tool_call_parser: Option<&str>,
    reasoning_parser: Option<&str>,
    requires_v1_jail: bool,
) -> anyhow::Result<()> {
    // Raw batch consumers also need model compatibility checks before parsing can fall back.
    validate_parser_version_for_mode(version, effective_tool_call_parser, reasoning_parser)?;
    if version == ParserVersion::V2 && requires_v1_jail && effective_tool_call_parser.is_none() {
        anyhow::bail!(
            "{}=2 was requested, but this tool choice requires the v1 tool-call jail",
            env_llm::DYN_PARSER_VERSION
        );
    }
    Ok(())
}

/// Whether a parser selector names the Beam family.
pub fn is_beam_parser(parser_name: Option<&str>) -> bool {
    parser_name
        .and_then(super::unified_parser::registration)
        .is_some_and(|entry| entry.descriptor.guidance.whole_turn)
}

fn validate_parser_version_for_mode(
    version: ParserVersion,
    tool_call_parser: Option<&str>,
    reasoning_parser: Option<&str>,
) -> anyhow::Result<()> {
    if tool_call_parser.is_none() && reasoning_parser.is_none() {
        return Ok(());
    }

    let selector_value = |parser: Option<&str>| {
        parser.map_or_else(|| "unset".to_string(), |name| format!("{name:?}"))
    };

    match version {
        ParserVersion::Auto
            if super::unified_parser::selected_family_for_selection(
                tool_call_parser,
                reasoning_parser,
                version,
            )
            .is_some() =>
        {
            // V2 restrictions apply after selection; supported V1 pairs keep their legacy path.
            dynamo_parsers_v2::validate_auto_unified_pair_in(
                &super::unified_parser::PARSER_REGISTRY,
                tool_call_parser,
                reasoning_parser,
            )
            .map_err(|error| {
                anyhow::anyhow!(
                    "{}=auto: {error}; got {} / {}",
                    env_llm::DYN_PARSER_VERSION,
                    selector_value(tool_call_parser),
                    selector_value(reasoning_parser),
                )
            })
        }
        ParserVersion::Auto | ParserVersion::V1 => {
            let mut unavailable = Vec::new();
            if let Some(name) = tool_call_parser
                && !name.is_empty()
                && !dynamo_parsers::tool_calling::parsers::get_tool_parser_map().contains_key(name)
            {
                unavailable.push(format!("--dyn-tool-call-parser={name:?}"));
            }
            // The V1 library folds case, but preprocessing controls use exact names.
            if let Some(name) = reasoning_parser
                && !V1_REASONING_PARSER_NAMES.contains(&name)
            {
                unavailable.push(format!("--dyn-reasoning-parser={name:?}"));
            }
            if !unavailable.is_empty() {
                let mode = if version == ParserVersion::Auto {
                    "auto"
                } else {
                    "1"
                };
                anyhow::bail!(
                    "{}={mode}: configured selectors --dyn-tool-call-parser={tool_call_parser}, \
                    --dyn-reasoning-parser={reasoning_parser} select V1, which has no compatible v1 parser for {}. \
                     Use exact, case-sensitive names supported by V1 in each selector, or use auto/2 with selectors for \
                     the same Unified V2 family (one selector may be omitted).",
                    env_llm::DYN_PARSER_VERSION,
                    unavailable.join(", "),
                    tool_call_parser = selector_value(tool_call_parser),
                    reasoning_parser = selector_value(reasoning_parser),
                );
            }
            Ok(())
        }
        ParserVersion::V2 => {
            if !super::unified_parser::is_v2_configured_family(tool_call_parser, reasoning_parser) {
                anyhow::bail!(
                    "{}=2 was requested, but the configured parser pair has no compatible unified v2 implementation: \
                    --dyn-tool-call-parser={tool_call_parser}, --dyn-reasoning-parser={reasoning_parser}. \
                     Select names for the same Unified V2 family (one selector may be omitted), \
                     or use auto/1 with names supported by V1 in each selector.",
                    env_llm::DYN_PARSER_VERSION,
                    tool_call_parser = selector_value(tool_call_parser),
                    reasoning_parser = selector_value(reasoning_parser),
                );
            }
            Ok(())
        }
    }
}

/// Whether `family` has a v2 parser and should bypass the v1 jail when [`enabled`].
pub(crate) fn supports_family(family: &str) -> bool {
    v2_family(family).is_some()
}

/// Selectable names in the linked unified parser registry.
pub fn unified_family_names() -> &'static [&'static str] {
    super::unified_parser::family_names()
}

/// Describe the active parser registry without constructing parser state.
pub fn parser_registry_json() -> serde_json::Result<String> {
    let parsers = super::unified_parser::PARSER_REGISTRY
        .iter()
        .map(|entry| {
            let mut descriptor = serde_json::to_value(&entry.descriptor)?;
            descriptor["source"] = if entry.is_vendor() {
                "vendor"
            } else {
                "builtin"
            }
            .into();
            Ok(descriptor)
        })
        .collect::<serde_json::Result<Vec<_>>>()?;
    serde_json::to_string(&serde_json::json!({ "parsers": parsers }))
}

use super::unified_parser::to_v2_tools;

/// Batch (non-streaming) path: run the whole response text through the `family` v2
/// parser's complete lifecycle and map the coalesced calls back onto the v1
/// `(tool_calls, normal_text)` tuple the aggregator consumes. No jail involved; a
/// call truncated mid parameter value is dropped (returns zero calls, empty text).
pub(crate) fn parse_complete(
    content: &str,
    tools: Option<&[ToolDefinition]>,
    family: &str,
) -> anyhow::Result<(Vec<ToolCallResponse>, String)> {
    let family = canonical_family(family);
    let content = if super::unified_parser::registration(family).is_some_and(|entry| {
        entry.descriptor.native_grammar == dynamo_parsers_v2::unified::NativeGrammar::GlmXml
    }) {
        let incomplete_start = super::unified_parser::glm_unfinished_call(
            family,
            content,
            dynamo_parsers_v2::UnifiedParserStartingState::Response,
        )?;
        &content[..incomplete_start.unwrap_or(content.len())]
    } else {
        content
    };
    let v2_tools = to_v2_tools(tools);
    let mut parser = create_tool_parser_for_family(family, &v2_tools)?;
    let result = parser.parse_complete(content)?;

    let tool_calls = result
        .calls
        .into_iter()
        .map(|call| ToolCallResponse {
            id: format!("call-{}", Uuid::new_v4()),
            tp: ToolCallType::Function,
            function: CalledFunction {
                name: call.name.unwrap_or_default(),
                arguments: call.arguments,
            },
        })
        .collect();

    Ok((tool_calls, result.normal_text))
}

/// Convert the two guided-JSON response shapes into parser-native tool calls.
///
/// Named guidance emits only the selected tool's argument object. Required guidance
/// emits one call envelope or an array of envelopes. This conversion is family-neutral:
/// This legacy conversion is used outside the shared unified route, whose parser
/// consumes the same constraint directly and retains ordered reasoning spans.
pub(crate) fn parse_complete_guided_json(
    content: &str,
    constraint: &GuidedToolConstraint,
) -> anyhow::Result<Vec<ToolCallResponse>> {
    fn response(name: String, arguments: &serde_json::Value) -> anyhow::Result<ToolCallResponse> {
        Ok(ToolCallResponse {
            id: format!("call-{}", Uuid::new_v4()),
            tp: ToolCallType::Function,
            function: CalledFunction {
                name,
                arguments: serde_json::to_string(arguments)?,
            },
        })
    }

    let payload: serde_json::Value = serde_json::from_str(content.trim())?;
    match constraint {
        GuidedToolConstraint::GuidedJsonNamed { tool_name } => {
            anyhow::ensure!(
                payload.is_object(),
                "named guided payload must be an object"
            );
            Ok(vec![response(tool_name.clone(), &payload)?])
        }
        GuidedToolConstraint::GuidedJsonRequired => {
            let envelopes = match &payload {
                serde_json::Value::Array(envelopes) => envelopes.as_slice(),
                serde_json::Value::Object(_) => std::slice::from_ref(&payload),
                _ => anyhow::bail!("required guided payload must be an object or array"),
            };
            envelopes
                .iter()
                .map(|envelope| {
                    let object = envelope
                        .as_object()
                        .ok_or_else(|| anyhow::anyhow!("guided call envelope must be an object"))?;
                    let name = object
                        .get("name")
                        .and_then(serde_json::Value::as_str)
                        .ok_or_else(|| {
                            anyhow::anyhow!("guided call envelope has no string name")
                        })?;
                    let arguments = object
                        .get("parameters")
                        .or_else(|| object.get("arguments"))
                        .ok_or_else(|| anyhow::anyhow!("guided call envelope has no arguments"))?;
                    response(name.to_string(), arguments)
                })
                .collect()
        }
        GuidedToolConstraint::None
        | GuidedToolConstraint::StructuralTag
        | GuidedToolConstraint::BeamTurnGrammar { .. } => {
            anyhow::bail!("request did not install guided JSON")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deepseek_v4_engine_aliases_select_the_v2_family() {
        for alias in ["deepseek_v4", "deepseek-v4", "deepseekv4"] {
            assert!(supports_family(alias), "unsupported alias: {alias}");
            assert_eq!(canonical_family(alias), "deepseek_v4");
        }
    }

    #[test]
    fn parser_versions_accept_numeric_values_and_reject_aliases() {
        for (tool, reasoning) in [
            ("deepseek_v4", "deepseek_v4"),
            ("gemma4", "gemma4"),
            ("glm47", "glm45"),
            ("kimi_k2", "kimi_k25"),
            ("kimi_k3", "kimi_k3"),
            ("qwen3_coder", "qwen3"),
        ] {
            assert!(
                validate_parser_version_for_mode(ParserVersion::V1, Some(tool), Some(reasoning))
                    .is_ok(),
                "{tool}/{reasoning}"
            );
            assert!(
                validate_parser_version_for_mode(ParserVersion::V2, Some(tool), Some(reasoning))
                    .is_ok(),
                "{tool}/{reasoning}"
            );
        }
        assert!(
            validate_parser_version_for_mode(
                ParserVersion::V1,
                Some("deepseek_v41"),
                Some("deepseek_v41")
            )
            .is_err()
        );
    }

    #[test]
    fn parser_validation_preserves_supported_split_and_unified_configurations() {
        for version in [ParserVersion::Auto, ParserVersion::V1] {
            for (tool, reasoning) in [
                (Some("hermes"), Some("qwen3")),
                (None, Some("qwen3")),
                (Some(""), Some("qwen3")),
            ] {
                assert!(
                    validate_parser_version_for_mode(version, tool, reasoning).is_ok(),
                    "{version:?} {tool:?} {reasoning:?}"
                );
            }
        }
        for version in [ParserVersion::Auto, ParserVersion::V2] {
            assert!(validate_parser_version_for_mode(version, Some("muse_glimmer"), None).is_ok());
        }
    }

    #[test]
    fn auto_rejects_unavailable_split_parser_combinations() {
        for (tool, reasoning, missing_flag, missing_name) in [
            (
                "muse_glimmer",
                "qwen3",
                "--dyn-tool-call-parser",
                "muse_glimmer",
            ),
            (
                "hermes",
                "muse_glimmer",
                "--dyn-reasoning-parser",
                "muse_glimmer",
            ),
            (
                "unknown_tool",
                "qwen3",
                "--dyn-tool-call-parser",
                "unknown_tool",
            ),
            ("Hermes", "qwen3", "--dyn-tool-call-parser", "Hermes"),
            ("hermes", "", "--dyn-reasoning-parser", "\"\""),
            ("", "muse_glimmer", "--dyn-reasoning-parser", "muse_glimmer"),
        ] {
            let error =
                validate_parser_version_for_mode(ParserVersion::Auto, Some(tool), Some(reasoning))
                    .expect_err("an unavailable V1 fallback must fail before parsing")
                    .to_string();
            for expected in [
                "DYN_PARSER_VERSION=auto",
                missing_flag,
                missing_name,
                "Unified",
            ] {
                assert!(error.contains(expected), "missing {expected:?}: {error}");
            }
        }
        let error =
            validate_parser_version_for_mode(ParserVersion::V2, Some("hermes"), Some("qwen3"))
                .unwrap_err()
                .to_string();
        for expected in [
            "DYN_PARSER_VERSION=2",
            "--dyn-tool-call-parser=\"hermes\"",
            "--dyn-reasoning-parser=\"qwen3\"",
            "same Unified V2 family",
        ] {
            assert!(error.contains(expected), "missing {expected:?}: {error}");
        }
    }

    #[test]
    fn v1_reasoning_selector_spelling_matches_preprocessing() {
        for version in [ParserVersion::Auto, ParserVersion::V1] {
            for name in ["qwen3", "deepseek_r1", "kimi_k25"] {
                assert!(validate_parser_version_for_mode(version, None, Some(name)).is_ok());
            }
            for name in ["QWEN3", "DEEPSEEK_R1", "KIMI_K25", "Kimi_k25"] {
                let error = validate_parser_version_for_mode(version, None, Some(name))
                    .expect_err("V1 spelling must match preprocessing's selector controls")
                    .to_string();
                assert!(error.contains(name), "{error}");
                assert!(error.contains("case-sensitive"), "{error}");
            }
        }
    }

    #[test]
    fn selector_errors_use_plain_values() {
        for (version, tool, reasoning, expected) in [
            (
                ParserVersion::Auto,
                Some("beam"),
                None,
                "got \"beam\" / unset",
            ),
            (
                ParserVersion::V1,
                None,
                Some("unknown_reasoning"),
                "--dyn-tool-call-parser=unset, --dyn-reasoning-parser=\"unknown_reasoning\"",
            ),
            (
                ParserVersion::V2,
                Some("unknown_parser"),
                None,
                "--dyn-tool-call-parser=\"unknown_parser\", --dyn-reasoning-parser=unset",
            ),
        ] {
            let error = validate_parser_version_for_mode(version, tool, reasoning)
                .unwrap_err()
                .to_string();
            assert!(error.contains(expected), "{error}");
            assert!(!error.contains("Some("), "{error}");
            assert!(!error.contains("None"), "{error}");
        }
    }

    #[test]
    fn parser_version_rejects_unavailable_generations() {
        assert!(
            validate_parser_version_for_mode(ParserVersion::V1, Some("muse_glimmer"), None)
                .is_err()
        );
        assert!(validate_parser_version_for_mode(ParserVersion::V1, None, Some("muse")).is_err());
        assert!(
            validate_parser_version_for_mode(ParserVersion::V1, Some("qwen3_coder"), Some("qwen3"))
                .is_ok()
        );
        assert!(
            validate_parser_version_for_mode(ParserVersion::Auto, Some("muse_glimmer"), None)
                .is_ok()
        );
        // Beam in one slot only is a configuration error under `auto`.
        assert!(validate_parser_version_for_mode(ParserVersion::Auto, Some("beam"), None).is_err());
        assert!(
            validate_parser_version_for_mode(ParserVersion::Auto, Some("hermes"), Some("beam"))
                .is_err()
        );
        assert!(
            validate_parser_version_for_mode(ParserVersion::Auto, Some("beam"), Some("beam"))
                .is_ok()
        );
        assert!(
            validate_parser_version_for_mode(ParserVersion::V2, Some("muse_glimmer"), None).is_ok()
        );
        assert!(
            validate_parser_version_for_mode(ParserVersion::V2, Some("qwen3_coder"), Some("qwen3"))
                .is_ok()
        );
        assert!(
            validate_parser_version_for_mode(ParserVersion::V2, None, Some("muse_glimmer")).is_ok()
        );
        assert!(
            validate_parser_version_for_mode(
                ParserVersion::V2,
                Some("muse_glimmer"),
                Some("muse_glimmer")
            )
            .is_ok()
        );
        assert!(
            validate_parser_version_for_mode(
                ParserVersion::V2,
                Some("qwen3_coder"),
                Some("hermes")
            )
            .is_err()
        );
        assert!(
            validate_parser_version_for_mode(ParserVersion::V2, Some("unknown_parser"), None)
                .is_err()
        );
        assert!(validate_tool_request_mode(ParserVersion::V2, None, None, true).is_err());
        for alias in ["deepseek_v4", "deepseek-v4", "deepseekv4"] {
            assert!(validate_parser_version_for_mode(ParserVersion::V2, Some(alias), None).is_ok());
            assert!(supports_family(alias));
        }
    }

    #[test]
    fn glm47_parser_version_validation_and_v2_family_support() {
        assert!(supports_family("glm47"));
        assert!(!supports_family("glm45"));

        for version in [ParserVersion::Auto, ParserVersion::V2] {
            for (tool, reasoning) in [
                (Some("glm47"), None),
                (Some("glm47"), Some("glm45")),
                (Some("glm47"), Some("glm47")),
                (None, Some("glm45")),
                (None, Some("glm47")),
            ] {
                assert!(
                    validate_parser_version_for_mode(version, tool, reasoning).is_ok(),
                    "{version:?} {tool:?}/{reasoning:?}"
                );
            }
        }
        assert!(validate_parser_version_for_mode(ParserVersion::V1, Some("glm47"), None).is_ok());
        assert!(
            validate_parser_version_for_mode(ParserVersion::V1, Some("glm47"), Some("glm45"))
                .is_ok()
        );
        assert!(validate_parser_version_for_mode(ParserVersion::V1, None, Some("glm45")).is_ok());
        assert!(
            validate_parser_version_for_mode(ParserVersion::V1, Some("glm47"), Some("glm47"))
                .is_err()
        );
        assert!(validate_parser_version_for_mode(ParserVersion::V1, Some("glm45"), None).is_err());
    }
}
