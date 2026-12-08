// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// Ordered, already-decoded parser events owned by the Rust frontend.
/// This state never crosses the worker wire and must not be parsed as text again.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenParserOutput {
    pub events: Vec<dynamo_parsers_v2::UnifiedParserEvent>,
    pub separate_reasoning: bool,
    pub has_tool_calls: bool,
}
