// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashSet;

/// A catalog engine an ingress needs. These are engine interfaces, not wire protocols.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum EngineKind {
    Chat,
    Completions,
    Embeddings,
    Classify,
    Pooling,
    Rerank,
    Images,
    Videos,
    Audios,
    Transcriptions,
    Realtime,
    Actions,
    Tensor,
    Decision,
    /// Raw generation restricted to workers advertising this format's capability.
    Generate(&'static str),
}

/// The serving engines to build for discovered workers.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EngineRequirements(HashSet<EngineKind>);

impl EngineRequirements {
    /// The standard catalog, without opt-in decision and native generate engines.
    pub fn standard() -> Self {
        use EngineKind::*;
        [
            Chat,
            Completions,
            Embeddings,
            Classify,
            Pooling,
            Rerank,
            Images,
            Videos,
            Audios,
            Transcriptions,
            Realtime,
            Actions,
            Tensor,
        ]
        .into_iter()
        .collect()
    }

    pub fn contains(&self, kind: EngineKind) -> bool {
        self.0.contains(&kind)
    }

    pub fn insert(&mut self, kind: EngineKind) {
        self.0.insert(kind);
    }

    pub fn iter(&self) -> impl Iterator<Item = EngineKind> + '_ {
        self.0.iter().copied()
    }
}

impl FromIterator<EngineKind> for EngineRequirements {
    fn from_iter<T: IntoIterator<Item = EngineKind>>(kinds: T) -> Self {
        Self(kinds.into_iter().collect())
    }
}
