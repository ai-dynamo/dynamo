// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_kv_router::plugins::request_classifier::TokenHistoryDomain;
use std::collections::{BTreeSet, HashMap};
use std::ops::Bound::{Included, Unbounded};

use std::time::Duration;
use tokio::time::Instant;

const IDLE_WINDOW: Duration = Duration::from_secs(30 * 60);

/// Isolated-replica prefix history for one agent, across its cache namespaces.
#[derive(Default)]
pub struct SessionHistory {
    domains: HashMap<TokenHistoryDomain, History>,
    active: usize,
    last_end: Option<Instant>,
}

impl SessionHistory {
    pub fn cached(
        &mut self,
        domain: &TokenHistoryDomain,
        prompt: &[u32],
        arrival: Instant,
    ) -> usize {
        if self.active == 0
            && self
                .last_end
                .is_some_and(|end| arrival.saturating_duration_since(end) >= IDLE_WINDOW)
        {
            self.domains.clear();
            self.last_end = None;
        }
        self.domains
            .get(domain)
            .map_or(0, |history| history.cached(prompt))
    }

    pub fn start_call(&mut self) {
        self.active += 1;
    }

    pub fn finish_call(
        &mut self,
        end: Instant,
        transcript: Option<(&TokenHistoryDomain, &[u32], &[u32])>,
    ) {
        self.active -= 1;
        self.last_end = Some(self.last_end.map_or(end, |last| last.max(end)));
        if let Some((domain, prompt, output)) = transcript
            && !output.is_empty()
        {
            self.domains
                .entry(domain.clone())
                .or_default()
                .record(prompt, output);
        }
    }
}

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
    use super::*;

    #[test]
    fn all_namespaces_expire_after_thirty_idle_minutes_and_warm_again() {
        let end = Instant::now();
        let a = TokenHistoryDomain::default();
        let b = TokenHistoryDomain {
            model: "other".into(),
            ..Default::default()
        };
        let mut history = SessionHistory::default();
        for domain in [&a, &b] {
            history.start_call();
            history.finish_call(end, Some((domain, &[1, 2], &[3])));
        }
        assert_eq!(
            history.cached(&a, &[1, 2, 3], end + IDLE_WINDOW - Duration::from_nanos(1)),
            3
        );
        assert_eq!(history.cached(&a, &[1, 2, 3], end + IDLE_WINDOW), 0);
        history.start_call();
        history.finish_call(end + IDLE_WINDOW, Some((&a, &[9], &[8])));
        assert_eq!(history.cached(&b, &[1, 2, 3], end + IDLE_WINDOW), 0);
        assert_eq!(history.cached(&a, &[1, 2, 3], end + IDLE_WINDOW), 0);
        assert_eq!(history.cached(&a, &[9, 8], end + IDLE_WINDOW), 2);
    }

    #[test]
    fn overlapping_calls_start_the_idle_window_at_the_latest_host_completion() {
        let start = Instant::now();
        let end = start + IDLE_WINDOW * 2;
        let domain = TokenHistoryDomain::default();
        let mut history = SessionHistory::default();
        history.start_call();
        history.start_call();
        history.finish_call(start, Some((&domain, &[1], &[2])));
        assert_eq!(history.cached(&domain, &[1, 2], end), 2);
        history.start_call();
        history.finish_call(end, None);
        history.finish_call(end - Duration::from_secs(1), None);
        assert_eq!(
            history.cached(&domain, &[1, 2], end + IDLE_WINDOW - Duration::from_secs(1)),
            2
        );
        assert_eq!(history.cached(&domain, &[1, 2], end + IDLE_WINDOW), 0);
    }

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
