// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The source of a LoRA adapter that a request loads at run time.

use std::fmt;

use serde::{Deserialize, Serialize};

/// Where a worker fetches a runtime LoRA adapter from. The frontend sends it to the
/// worker on the preprocessed request.
///
/// The URI can name a private artifact, so `Debug` prints a placeholder. Serde writes
/// the value itself, because the worker needs it.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RuntimeLoraSourceUri(String);

impl RuntimeLoraSourceUri {
    pub fn new(value: String) -> Self {
        Self(value)
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for RuntimeLoraSourceUri {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("<redacted-runtime-lora-uri>")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_uri_debug_is_redacted_but_serde_preserves_wire_value() {
        let source = RuntimeLoraSourceUri::new(
            "wandb-artifact:///team/private/adapter:v7?harmless=value".to_string(),
        );
        assert_eq!(format!("{source:?}"), "<redacted-runtime-lora-uri>");
        assert_eq!(
            serde_json::to_string(&source).unwrap(),
            "\"wandb-artifact:///team/private/adapter:v7?harmless=value\""
        );
    }
}
