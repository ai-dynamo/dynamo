// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `round-robin`: one shared rotation over the workers.

use std::sync::atomic::{AtomicU64, Ordering};

use super::no_candidates;
use dynamo_kv_router::plugins::worker_selection::*;

/// One shared rotation over the workers.
pub const ROUND_ROBIN: &str = "round-robin";

#[derive(Default)]
pub(super) struct RoundRobinPicker {
    cursor: AtomicU64,
}

impl WorkerPicker for RoundRobinPicker {
    fn pick(
        &self,
        request: &WorkerSelectionRequest<'_>,
        input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        if input.is_empty() {
            return Err(no_candidates());
        }
        let cursor = if request.is_preview() {
            self.cursor.load(Ordering::Relaxed)
        } else {
            self.cursor.fetch_add(1, Ordering::Relaxed)
        };
        #[cfg(feature = "rattle")]
        let row = super::rattle::row_of(cursor, input.len());
        #[cfg(not(feature = "rattle"))]
        let row = round_robin(cursor, input.len());
        row.ok_or_else(no_candidates)
    }
}

/// The position `cursor` reaches in a rotation over `len` candidates.
#[cfg_attr(feature = "rattle", allow(dead_code))]
#[inline]
pub(super) fn round_robin(cursor: u64, len: usize) -> Option<usize> {
    (len > 0).then(|| cursor as usize % len)
}
