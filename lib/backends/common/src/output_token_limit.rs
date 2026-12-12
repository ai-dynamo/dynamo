// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The worker output-token ceiling (`--max-output-tokens` / `DYN_OUTPUT_TOKEN_LIMIT`).
//!
//! Mirrors `cap_output_tokens` in `components/src/dynamo/common/output_token_limit.py`,
//! so sidecar and in-process workers apply the same rule.

use std::num::NonZeroU32;

use crate::error::{DynamoError, invalid_argument};

/// Caps `max_tokens` at `limit`, filling an omitted budget with the limit.
///
/// A smaller budget is kept. A `min_tokens` above the capped budget is an
/// invalid-argument error. With no limit, `max_tokens` is returned unchanged.
pub fn cap_output_tokens(
    max_tokens: Option<u32>,
    limit: Option<NonZeroU32>,
    min_tokens: Option<u32>,
) -> Result<Option<u32>, DynamoError> {
    let Some(limit) = limit else {
        return Ok(max_tokens);
    };
    let capped = max_tokens.map_or(limit.get(), |max| max.min(limit.get()));
    if let Some(min) = min_tokens
        && min > capped
    {
        return Err(invalid_argument(format!(
            "min_tokens ({min}) exceeds the effective maximum output tokens ({capped})"
        )));
    }
    Ok(Some(capped))
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMIT: Option<NonZeroU32> = NonZeroU32::new(131072);

    #[test]
    fn output_token_limit_caps_larger_and_omitted_budgets() {
        for (requested, expected) in [
            (None, 131072),
            (Some(1), 1),
            (Some(512), 512),
            (Some(131072), 131072),
            (Some(131073), 131072),
            (Some(1000000), 131072),
        ] {
            assert_eq!(
                cap_output_tokens(requested, LIMIT, None).unwrap(),
                Some(expected),
                "requested {requested:?}"
            );
        }
    }

    #[test]
    fn output_token_limit_unset_preserves_budget() {
        for requested in [None, Some(16), Some(1000000)] {
            assert_eq!(cap_output_tokens(requested, None, None).unwrap(), requested);
        }
    }

    #[test]
    fn output_token_limit_rejects_incompatible_minimum() {
        for (requested, minimum) in [(Some(1000000), 131073), (Some(512), 513), (None, 131073)] {
            let err = cap_output_tokens(requested, LIMIT, Some(minimum)).unwrap_err();
            assert!(
                err.to_string().contains("effective maximum output tokens"),
                "{err}"
            );
        }
    }

    #[test]
    fn output_token_limit_allows_minimum_at_ceiling() {
        assert_eq!(
            cap_output_tokens(Some(1000000), LIMIT, Some(131072)).unwrap(),
            Some(131072)
        );
    }
}
