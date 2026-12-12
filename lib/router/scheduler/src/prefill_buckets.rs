// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashSet;

use serde::Deserialize;

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrefillBuckets {
    default: DefaultPrefill,
    buckets: Vec<PrefillBucket>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
struct DefaultPrefill {
    group: String,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PrefillBucket {
    name: String,
    pub(crate) group: String,
    #[serde(rename = "match")]
    criteria: BucketMatch,
    #[serde(default)]
    allow_default_borrow: bool,
    default_busy_threshold: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
struct BucketMatch {
    min_input_tokens: Option<usize>,
    cache_hit_ratio_below: Option<f64>,
}

impl PrefillBuckets {
    pub fn validate(&self) -> Result<(), String> {
        if self.default.group.trim().is_empty() {
            return Err("prefill_buckets.default.group must not be empty".into());
        }
        let mut names = HashSet::new();
        for bucket in &self.buckets {
            let invalid = |message| format!("prefill bucket {:?}: {message}", bucket.name);
            if bucket.name.trim().is_empty()
                || bucket.name == "default"
                || !names.insert(bucket.name.as_str())
            {
                return Err(invalid("expected a unique, non-default name"));
            }
            if bucket.group.trim().is_empty() {
                return Err(invalid("group must not be empty"));
            }
            if bucket.criteria.min_input_tokens.is_none()
                && bucket.criteria.cache_hit_ratio_below.is_none()
            {
                return Err(invalid("match must contain at least one condition"));
            }
            if bucket
                .criteria
                .cache_hit_ratio_below
                .is_some_and(|ratio| !(0.0..=1.0).contains(&ratio))
            {
                return Err(invalid("cache_hit_ratio_below must be in [0, 1]"));
            }
            if bucket.allow_default_borrow && bucket.default_busy_threshold.is_none() {
                return Err(invalid(
                    "allow_default_borrow requires default_busy_threshold",
                ));
            }
            if bucket
                .default_busy_threshold
                .is_some_and(|threshold| !threshold.is_finite() || threshold < 0.0)
            {
                return Err(invalid(
                    "default_busy_threshold must be finite and nonnegative",
                ));
            }
        }
        Ok(())
    }

    pub fn needs_cache(&self) -> bool {
        self.buckets.iter().any(|bucket| {
            bucket.criteria.cache_hit_ratio_below.is_some() || bucket.allow_default_borrow
        })
    }

    pub(crate) fn default_group(&self) -> &str {
        &self.default.group
    }

    pub(crate) fn matching_group(
        &self,
        input_tokens: usize,
        cache_hit_ratio: impl FnOnce() -> Option<f64>,
    ) -> Option<&str> {
        let ratio = std::cell::LazyCell::new(cache_hit_ratio);
        self.buckets.iter().find_map(|bucket| {
            (bucket
                .criteria
                .min_input_tokens
                .is_none_or(|minimum| input_tokens >= minimum)
                && bucket
                    .criteria
                    .cache_hit_ratio_below
                    .is_none_or(|maximum| (*ratio).is_some_and(|hit| hit < maximum)))
            .then_some(bucket.group.as_str())
        })
    }

    /// The lowest threshold of any bucket that opted its group into borrowing.
    pub(crate) fn default_busy_threshold(&self, group: &str) -> Option<f64> {
        if group == self.default_group() {
            return None;
        }
        self.buckets
            .iter()
            .filter(|bucket| bucket.allow_default_borrow && bucket.group == group)
            .filter_map(|bucket| bucket.default_busy_threshold)
            .reduce(f64::min)
    }

    pub fn can_borrow(&self) -> bool {
        self.buckets
            .iter()
            .any(|bucket| bucket.allow_default_borrow && bucket.group != self.default_group())
    }

    pub(crate) fn can_borrow_at(&self, default_busy: f64) -> bool {
        self.buckets.iter().any(|bucket| {
            bucket.allow_default_borrow
                && bucket.group != self.default_group()
                && bucket
                    .default_busy_threshold
                    .is_some_and(|limit| default_busy > limit)
        })
    }
}

pub(crate) fn worker_group(taints: &HashSet<String>) -> Option<&str> {
    let mut labels = taints
        .iter()
        .filter_map(|taint| taint.strip_prefix("prefill-group="));
    let group = labels.next()?;
    (!group.is_empty() && labels.next().is_none()).then_some(group)
}
