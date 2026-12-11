// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Consistent-hashing / approximate KV-aware pool selection.
//!
//! Combines Highest-Random-Weight (HRW) pool ranking, bounded-load spillover,
//! and zero-tokenizer adaptive branch-point prefix hashing so requests with
//! shared prefixes land on the same warm pool without external state or
//! tokenization on the Global Frontend hot path.

mod adaptive;
mod prompt;
mod selector;

pub use adaptive::{
    AdaptivePrefixConfig, AdaptivePrefixHasher, AdaptivePrefixStats, AdaptivePrefixTelemetry,
};
pub use prompt::{PromptFields, PromptPrefix, extract_prompt_fields};
pub use selector::{ConsistentHashConfig, ConsistentHashSelector};
