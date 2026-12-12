// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Decisions supplied by a policy; the ledger owns reservations and lifecycle changes.

use std::sync::Arc;

pub(crate) trait AdmissionPolicy: Send + Sync {
    fn snapshot(&self) -> Arc<dyn AdmissionDecisions>;
}

/// One immutable decision generation. Larger score, then earlier arrival, orders resumes.
pub(crate) trait AdmissionDecisions: Send + Sync {
    fn resume_priority(&self, session_id: &str) -> Option<(f64, f64)>;
    fn allow_exception(&self, _request_id: &str) -> bool {
        false
    }
}
