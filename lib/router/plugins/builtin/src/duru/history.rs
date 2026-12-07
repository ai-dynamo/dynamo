// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeSet;
use std::ops::Bound::{Included, Unbounded};

/// Maximal completed token sequences for an agent in one logical cache namespace.
/// Retaining only leaves keeps a linear conversation in one entry, including its outputs.
#[derive(Default)]
pub struct History {
    leaves: BTreeSet<Vec<u32>>,
}

impl History {
    pub fn cached(&self, prompt: &[u32]) -> usize {
        // All sequences sharing any given prefix are contiguous in lexicographic order.
        let lower = self
            .leaves
            .range::<[u32], _>((Unbounded, Included(prompt)))
            .next_back();
        let upper = self
            .leaves
            .range::<[u32], _>((Included(prompt), Unbounded))
            .next();
        [lower, upper]
            .into_iter()
            .flatten()
            .map(|seq| seq.iter().zip(prompt).take_while(|(a, b)| a == b).count())
            .max()
            .unwrap_or(0)
    }

    pub fn record(&mut self, prompt: &[u32], output: &[u32]) {
        let mut transcript = Vec::with_capacity(prompt.len() + output.len());
        transcript.extend_from_slice(prompt);
        transcript.extend_from_slice(output);
        let tokens = transcript.as_slice();
        let mut after = self.leaves.range::<[u32], _>((Included(tokens), Unbounded));
        if after.next().is_some_and(|leaf| leaf.starts_with(tokens)) {
            return;
        }
        let mut before = self.leaves.range::<[u32], _>((Unbounded, Included(tokens)));
        if let Some(len) = before
            .next_back()
            .filter(|leaf| tokens.starts_with(leaf))
            .map(Vec::len)
        {
            self.leaves.remove(&tokens[..len]);
        }
        self.leaves.insert(transcript);
    }
}

#[cfg(test)]
mod tests {
    use super::History;

    #[test]
    fn retains_generated_prefixes_across_branches() {
        let mut history = History::default();
        history.record(&[1, 2], &[3, 4]);
        assert_eq!(history.cached(&[1, 2, 3, 4, 5]), 4);
        history.record(&[1, 2, 3, 4, 5], &[6]);
        history.record(&[1, 2, 7], &[8]);
        history.record(&[1, 2], &[3]);
        assert_eq!(history.leaves.len(), 2);
        assert_eq!(history.cached(&[1, 2, 3, 4, 5, 6, 7]), 6);
        assert_eq!(history.cached(&[1, 2, 7, 9]), 3);
        assert_eq!(history.cached(&[9, 2, 7, 8]), 0);
    }
}
