// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Parser selection that the Dynamo frontend's protocol crates read.
//!
//! It lives below `dynamo-runtime`, so `dynamo-frontend-protocols` reads it without
//! linking the runtime. The runtime re-exports [`ParserVersion`] and
//! [`selected_parser_version`] from its `config` module. The variable names are in
//! `dynamo-env-names`.

use anyhow::Result;
use std::sync::OnceLock;

/// Parser generation shared by startup validation and frontend routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParserVersion {
    Auto,
    V1,
    V2,
}

impl TryFrom<Option<&str>> for ParserVersion {
    type Error = anyhow::Error;

    fn try_from(value: Option<&str>) -> Result<Self> {
        use dynamo_env_names::llm::DYN_PARSER_VERSION;
        match value {
            Some("1") => Ok(Self::V1),
            Some("2") => Ok(Self::V2),
            Some("auto") | None => Ok(Self::Auto),
            Some(value) => {
                anyhow::bail!("{DYN_PARSER_VERSION} must be unset, auto, 1, or 2; got {value:?}")
            }
        }
    }
}

/// Read parser startup configuration once so request routing cannot diverge from it.
pub fn selected_parser_version() -> Result<ParserVersion> {
    use dynamo_env_names::llm::{DYN_ENABLE_EXPERIMENTAL_PARSERS_V2, DYN_PARSER_VERSION};
    static VERSION: OnceLock<Result<ParserVersion, String>> = OnceLock::new();
    VERSION
        .get_or_init(|| {
            let version = match std::env::var(DYN_PARSER_VERSION) {
                Ok(value) => ParserVersion::try_from(Some(value.as_str())),
                Err(std::env::VarError::NotPresent) => ParserVersion::try_from(None),
                Err(std::env::VarError::NotUnicode(_)) => Err(anyhow::anyhow!(
                    "{DYN_PARSER_VERSION} must be unset, auto, 1, or 2; value is not valid UTF-8"
                )),
            };
            let experimental = std::env::var_os(DYN_ENABLE_EXPERIMENTAL_PARSERS_V2);
            let enabled = experimental
                .as_ref()
                .map(|value| {
                    let value = value.to_str().ok_or_else(|| {
                        anyhow::anyhow!("value is not valid UTF-8")
                    })?;
                    dynamo_truthy::parse_bool(value).map_err(|error| {
                        anyhow::anyhow!("{DYN_ENABLE_EXPERIMENTAL_PARSERS_V2}={value:?} is not a valid boolean: {error}")
                    })
                })
                .transpose();

            let selection = match (enabled, version) {
                (Ok(Some(true)), Ok(ParserVersion::V1))
                | (Ok(Some(false)), Ok(ParserVersion::V2)) => Err(anyhow::anyhow!(
                    "conflicting parser settings: {DYN_ENABLE_EXPERIMENTAL_PARSERS_V2}={:?} conflicts with {DYN_PARSER_VERSION}={:?}",
                    experimental.as_ref().map(|value| value.to_string_lossy()),
                    std::env::var_os(DYN_PARSER_VERSION)
                        .map(|value| value.to_string_lossy().into_owned())
                )),
                (Err(error), _) => Err(error),
                (Ok(_), Err(error)) => Err(error),
                (Ok(Some(true)), Ok(ParserVersion::Auto)) => Ok(ParserVersion::V2),
                (Ok(Some(false)) | Ok(None), Ok(ParserVersion::Auto)) => Ok(ParserVersion::Auto),
                (Ok(Some(false)), Ok(ParserVersion::V1)) => Ok(ParserVersion::V1),
                (Ok(Some(true)), Ok(ParserVersion::V2)) => Ok(ParserVersion::V2),
                (Ok(None), Ok(ParserVersion::V1)) => Ok(ParserVersion::V1),
                (Ok(None), Ok(ParserVersion::V2)) => Ok(ParserVersion::V2),
            };

            if let Some(raw_value) = experimental.as_ref() {
                let value = raw_value.to_str().unwrap_or("<non-UTF-8>");
                let resolved = selection
                    .as_ref()
                    .map(|selection| format!("{selection:?}"))
                    .unwrap_or_else(|_| "invalid or conflicting settings".to_string());
                tracing::warn!(
                    target: "dynamo_unified",
                    value,
                    resolved_selection = %resolved,
                    "experimental V2 parser routing setting is present"
                );
            }

            selection.map_err(|error| error.to_string())
        })
        .as_ref()
        .copied()
        .map_err(|error| anyhow::anyhow!(error.clone()))
}

#[cfg(test)]
mod tests {
    use super::*;

    // `selected_parser_version` reads the process environment once, so its table of
    // settings runs in child processes in `dynamo-runtime`'s `config` tests.
    #[test]
    fn parser_version_parses_each_accepted_value() {
        assert_eq!(ParserVersion::try_from(None).unwrap(), ParserVersion::Auto);
        assert_eq!(
            ParserVersion::try_from(Some("auto")).unwrap(),
            ParserVersion::Auto
        );
        assert_eq!(
            ParserVersion::try_from(Some("1")).unwrap(),
            ParserVersion::V1
        );
        assert_eq!(
            ParserVersion::try_from(Some("2")).unwrap(),
            ParserVersion::V2
        );
        for value in ["v1", "v2", "", "3"] {
            let error = ParserVersion::try_from(Some(value)).unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains(dynamo_env_names::llm::DYN_PARSER_VERSION)
            );
        }
    }
}
