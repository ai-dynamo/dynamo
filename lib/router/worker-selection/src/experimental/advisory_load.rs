// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Engine-reported advisory load (for example, an action policy scheduler's estimated finish
//! time in milliseconds), read on demand by a hosted worker picker.
//!
//! Declare [`ADVISORY_LOAD`] and import [`AdvisoryLoadByRow`] to read a candidate's advisory
//! load. Reads are lock-free and return `None` when the picker did not declare [`ADVISORY_LOAD`],
//! when the host has no advisory load source for that worker, or for an out-of-range row.

use crate::{WorkerInputView, WorkerInputs};

/// Request each candidate's engine-reported advisory load during the picker callback.
pub const ADVISORY_LOAD: WorkerInputs = WorkerInputs::ADVISORY_LOAD;

mod sealed {
    pub trait Sealed {}
}

/// Reads a candidate's advisory load without allocating or blocking.
pub trait AdvisoryLoadByRow: sealed::Sealed {
    /// Read the engine-reported advisory load for candidate `row`, or `None` when absent.
    fn advisory_load(self, row: usize) -> Option<u64>;
}

impl sealed::Sealed for WorkerInputView<'_> {}

impl AdvisoryLoadByRow for WorkerInputView<'_> {
    fn advisory_load(self, row: usize) -> Option<u64> {
        self.advisory_load_for_row(row)
    }
}
